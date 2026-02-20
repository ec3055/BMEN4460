import torch
import numpy as np
import gc
import os
import nibabel as nib
import random
import argparse
from numpy.typing import NDArray
import torch.nn.functional as F
import sys
from models.MedSegMamba import MedSegMamba
from nibabel.processing import conform as nib_conform
from conform import rescale, conform, is_conform #fastsurfer conform functions
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from nilearn.image import resample_to_img
print('imports done')

# parser = argparse.ArgumentParser()
# parser.add_argument('--seed', default = 1000, type=int)

# parser.add_argument('--input_path', default='', type=str) 
# parser.add_argument('--output_T1_path', default=None, type=str) 
# parser.add_argument('--output_aseg_path', default=None, type=str)
# parser.add_argument('--output_hsf_path', default = None, type=str)
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--aseg_dir', type=str, required=True)
    parser.add_argument('--val_aseg_dir', type=str,required=True)
    parser.add_argument('--hsf_dir', type=str, required=True)
    parser.add_argument('--val_hsf_dir', type=str, required=True)
    parser.add_argument('--hsf_model_path', type=str, default=None)
    parser.add_argument('--input_dir', type=str, required=True)
    parser.add_argument('--val_input_dir', type=str, required=True)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--save_path', type=str, default='finetuned_model.pth')
    parser.add_argument('--no_conform', default=True, type=str2bool)

    parser.add_argument('--aseg_model_path', default='', type=str)

    parser.add_argument('--gpu_id', default=0, type=int) 

    parser.add_argument('--aseg_step_size', default=32, type=int)

    return parser.parse_args()

def match_files(aseg_dir, hsf_dir, input_dir):
    matched_aseg, matched_hsf, matched_input = [], [], []
    aseg_files = [f for f in os.listdir(aseg_dir) if f.endswith('.nii.gz')]
    hsf_files = [f for f in os.listdir(hsf_dir) if f.endswith('.nii.gz')]
    input_files = [f for f in os.listdir(input_dir)]

    aseg_core = {
        f.replace('aseg.', '').replace('.nii.gz', ''): f for f in aseg_files
    }

    hsf_core = {
        f.replace('RESIZED_hsf.', '').replace('_normalized', '').replace('.nii.gz', ''): f for f in hsf_files
    }
    input_core = {
        f.replace('.nii.gz', ''): f for f in input_files
    }

    matching_names = set(aseg_core.keys()).intersection(hsf_core.keys())

    for name in matching_names:
        matched_aseg.append(os.path.join(aseg_dir, aseg_core[name]))
        matched_hsf.append(os.path.join(hsf_dir, hsf_core[name]))
        matched_input.append(os.path.join(input_dir,input_core[name]))

    return matched_aseg, matched_hsf, matched_input

def conform_fn(input_img_path, no_conform=False, conformed_input_save_path=None):

    input_img = nib.load(input_img_path)
    orig_shape = input_img.shape
    orig_header = input_img.header
    orig_affine = input_img.affine
    conformed_input_img = None
    if no_conform:
        print('input shape', orig_shape)
        print(nib.aff2axcodes(input_img.affine))
        if nib.aff2axcodes(input_img.affine) ==('R', 'A', 'S'):
            print('rotate to LIA', flush=True)
            new_shape = (orig_shape[0], orig_shape[2], orig_shape[1])
        else:
            new_shape = (256,256,256) #default

        input_img = nib_conform(input_img, new_shape, orientation = 'LIA')
    else:
        if not is_conform(input_img, verbose = False):
            print('conform', input_img_path, flush=True)
            input_img = conform(input_img)
    if conformed_input_save_path is not None:
        try:
            nib.save(input_img, conformed_input_save_path)
            print('saved conformed t1:', conformed_input_save_path, flush=True)
        except:
            print('invalid conformed t1w dst:', conformed_input_save_path, flush=True)
    else:
        print('dont save conformed input', flush=True)

    input_img = input_img.get_fdata()
    scaled_raw_conformed_img = rescale(input_img, 0, 255)
    scaled_raw_conformed_img[input_img==0]==0
    conformed_input_img = np.uint8(np.rint(scaled_raw_conformed_img)) / 255

    print(np.min(conformed_input_img))
    print(np.max(conformed_input_img))
    print('conformed and rescaled intensity', flush=True)
    return conformed_input_img

from skimage.transform import resize

def reshape_to_target_shape(source_img, target_shape):
    # Get the data from the source image

    # Resize the image to the target shape
    reshaped_data = resize(source_img, target_shape, mode='constant', anti_aliasing=True)

    # Return a new Nifti image with the reshaped data and original affine
    return nib.Nifti1Image(reshaped_data, affine=source_img.affine)


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
# parser.add_argument('--no_conform', default=True, type=str2bool)

# parser.add_argument('--aseg_model_path', default='', type=str)
# parser.add_argument('--hsf_model_path', default='', type=str)

# parser.add_argument('--gpu_id', default=0, type=int) 

# parser.add_argument('--aseg_step_size', default=32, type=int)
# args = parser.parse_args()


class SegResDataset(Dataset):
    def __init__(self, aseg_paths, hsf_paths, input_paths):
        self.aseg_paths = aseg_paths
        self.hsf_paths = hsf_paths
        self.input_paths = input_paths

    def __len__(self):
        return len(self.aseg_paths)

    def __getitem__(self, idx):
        aseg = nib.load(self.aseg_paths[idx]).get_fdata()
        hsf = nib.load(self.hsf_paths[idx]).get_fdata()
        inputs = conform_fn(self.input_paths[idx])
        resampled_gt = resample_to_img(self.hsf_paths[idx], self.aseg_paths[idx], interpolation='nearest', force_resample=True)
        label_data = np.round(resampled_gt.get_fdata()).astype(np.int64)
        input_tensor, _ = get_cropped_input(aseg, inputs)
        target_tensor, _ = get_cropped_input(aseg, label_data)

        original_labels = [0,
        1203, 1204, 1205, 1206, 1208, 1209, 1210, 1211, 1212, 1214, 1215, 1226,
        2203, 2204, 2205, 2206, 2208, 2209, 2210, 2211, 2212, 2214, 2215, 2226]
        label_to_index = {label: idx for idx, label in enumerate(sorted(original_labels))}
        target_np = target_tensor.squeeze().cpu().numpy()

        # 3. Map original labels to index (0–23)
        mapped_np = np.vectorize(label_to_index.get)(target_np)  # shape [96, 96, 96]

        # 4. Convert back to tensor and reshape to [1, 96, 96, 96] for loss functions
        mapped_tensor = torch.from_numpy(mapped_np).long().unsqueeze(0)


        return input_tensor.float(), mapped_tensor.long()

def pad_or_crop_array(array, padding):
    slices = []
    for i, (pad_before, pad_after) in enumerate(padding):
        shape = array.shape[i]
        start = max(0, -pad_before)
        end = shape - max(0, -pad_after)
        slices+=[start, end]
    
    cropped_array = array[slices[0]:slices[1],slices[2]:slices[3],slices[4]:slices[5]]
    
    final_padding = []
    for pad_before, pad_after in padding:
        pad_before = max(0, pad_before)
        pad_after = max(0, pad_after)
        final_padding.append((pad_before, pad_after))
    
    padded_array = np.pad(cropped_array, final_padding, mode='constant', constant_values=0)
    return padded_array

def sequential_patch_iter(image: NDArray, patch_size=96, step=32):
    (H, W, D) = image.shape
    count=0
    #image_zeropadding = patch/2
    for z in range(0, D - patch_size+1, step):
        for y in range(0, W- patch_size+1, step):
            for x in range(0, H - patch_size+1, step):

                patch = np.float32(image[x : x + patch_size, y : y + patch_size, z : z + patch_size])

                coordinate = (x, y, z)
                count=count+1
                
                yield patch.squeeze(), coordinate, count #count starts from 1

def run_and_reconstruct(model, num_classes, image: NDArray, patch_size=96, step=32, device = torch.device('cuda')):
    
    (H, W, D) = image.shape
    reconstructed = torch.zeros((num_classes, H, W, D))
    
    model.eval()
    for patch, coordinate, count in iter(sequential_patch_iter(image, patch_size, step)):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        del count
        (x, y, z) = coordinate
        patch = torch.from_numpy(patch).float().squeeze().unsqueeze(0).unsqueeze(0)
        patch = patch.to(device)
        predicted_patch = None
        with torch.no_grad():
            predicted_patch = model(patch).cpu() # 1 1 96 96 96
            del patch
        #add the voted probability
        reconstructed[:, x : x + patch_size, y : y + patch_size, z : z + patch_size] = reconstructed[:, x : x + patch_size, y : y + patch_size, z : z + patch_size] + predicted_patch.squeeze()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    reconstructed = reconstructed.squeeze()
    reconstructed = F.softmax(reconstructed, dim=0)
    return reconstructed.numpy()

def before_and_after(array):
    before = np.argmax(array)
    after = len(array)-np.sum(array)-before
    return before, after

def crop_images_full_flush_single(conformed_img , step_size): #158, 170, 202 max raw

    valid_slices_x = ~np.all(conformed_img == 0, axis=(1, 2))
    valid_slices_y = ~np.all(conformed_img == 0, axis=(0, 2))
    valid_slices_z = ~np.all(conformed_img == 0, axis=(0, 1))

    pad_before_x, pad_after_x = before_and_after(valid_slices_x)
    pad_before_y, pad_after_y = before_and_after(valid_slices_y)
    pad_before_z, pad_after_z = before_and_after(valid_slices_z)

    # Crop the array to remove zero slices along each dimension
    cropped_conformed_img = conformed_img[valid_slices_x][:, valid_slices_y][:, :, valid_slices_z]
    
    original_shape = cropped_conformed_img.shape
    #print(original_shape)
    (depth_pad, height_pad, width_pad) = tuple((step_size-((dim-96) % step_size)) for dim in original_shape)
    
    depth_pad_before = depth_pad // 2
    depth_pad_after = depth_pad - depth_pad_before
    
    pad_before_x -= depth_pad_before
    pad_after_x -= depth_pad_after

    height_pad_before = height_pad // 2
    height_pad_after = height_pad - height_pad_before

    pad_before_y -= height_pad_before
    pad_after_y -= height_pad_after

    width_pad_before = width_pad // 2
    width_pad_after = width_pad - width_pad_before

    pad_before_z -= width_pad_before
    pad_after_z -= width_pad_after
    
    final_conformed_img = pad_or_crop_array(cropped_conformed_img, ((depth_pad_before, depth_pad_after),
                                                           (height_pad_before, height_pad_after),
                                                           (width_pad_before, width_pad_after)))
    
    padding = ((pad_before_x, pad_after_x),(pad_before_y, pad_after_y),(pad_before_z, pad_after_z))
    #return conformed_img, ((0,0),(0,0),(0,0))
    return final_conformed_img, padding

def map_fs_aseg_labels(volume, orig_mapping_dict = {0: 0, 4: 1, 5: 2, 7: 3, 8: 4, 10: 5, 11: 6, 12: 7, 13: 8, 14: 9, 15: 10, 16: 11, 17: 12, 18: 13, 24: 14, 26: 15, 28: 16, 31: 17, 43: 18, 44: 19, 46: 20, 47: 21, 49: 22, 50: 23, 51: 24, 52: 25, 53: 26, 54: 27, 58: 28, 60: 29, 63: 30, 77: 31}):
    #valid_classes = [0, 2, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 24, 26, 28, 31, 41, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60, 63, 77]
    #mapping = {value: index for index, value in enumerate(valid_classes)}
    reversed_mapping_dict = {value: key for key, value in orig_mapping_dict.items()}
    mapped_volume = np.vectorize(reversed_mapping_dict.get)(volume)
    return mapped_volume
def map_fs_hsf_labels(volume, FS60_hipp_classes = [0, 1203, 1204, 1205, 1206, 1208, 1209, 1210, 1211, 1212, 1214, 1215, 1226,
                        2203, 2204, 2205, 2206, 2208, 2209, 2210, 2211, 2212, 2214, 2215, 2226]):
    mapping = {index : value for index, value in enumerate(FS60_hipp_classes)}
    mapped_volume = np.vectorize(mapping.get)(volume)
    return mapped_volume

def run_aseg(aseg_model, input_img_path, no_conform = True, aseg_save_path = None, conformed_input_save_path = None, step_size = 32, device = torch.device('cuda')):
    print(f'step size {step_size}')
    fs_affine_matrix = np.array([
        [-1.0, 0.0, 0.0, 127.0],
        [0.0, 0.0, 1.0, -145.0],
        [0.0, -1.0, 0.0, 147.0],
        [0.0, 0.0, 0.0, 1.0]])
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # print()
    if not os.path.exists(input_img_path):
        return
    
    input_img = nib.load(input_img_path)
    orig_shape = input_img.shape
    orig_header = input_img.header
    orig_affine = input_img.affine
    conformed_input_img = None
    if no_conform:
        print('input shape', orig_shape)
        print(nib.aff2axcodes(input_img.affine))
        if nib.aff2axcodes(input_img.affine) ==('R', 'A', 'S'):
            print('rotate to LIA', flush=True)
            new_shape = (orig_shape[0], orig_shape[2], orig_shape[1])
        else:
            new_shape = (256,256,256) #default

        input_img = nib_conform(input_img, new_shape, orientation = 'LIA')
    else:
        if not is_conform(input_img, verbose = False):
            print('conform', input_img_path, flush=True)
            input_img = conform(input_img)
    if conformed_input_save_path is not None:
        try:
            nib.save(input_img, conformed_input_save_path)
            print('saved conformed t1:', conformed_input_save_path, flush=True)
        except:
            print('invalid conformed t1w dst:', conformed_input_save_path, flush=True)
    else:
        print('dont save conformed input', flush=True)

    input_img = input_img.get_fdata()
    scaled_raw_conformed_img = rescale(input_img, 0, 255)
    scaled_raw_conformed_img[input_img==0]==0
    conformed_input_img = np.uint8(np.rint(scaled_raw_conformed_img)) / 255 # convert to uchar like in conform and then scale between 0 and 1
    
    print(np.min(conformed_input_img))
    print(np.max(conformed_input_img))
    print('conformed and rescaled intensity', flush=True)
    del scaled_raw_conformed_img

    #ipdb.set_trace()
    cropped_conformed_img, padding = crop_images_full_flush_single(conformed_input_img, step_size)
    #ipdb.set_trace()
    print(cropped_conformed_img.shape, flush=True)
    print(padding, flush=True)
    print('aseg inference', flush=True)
    full_predicted_scan = run_and_reconstruct(aseg_model, num_classes = 32, image = cropped_conformed_img, patch_size=96, step=step_size, device = device)
    full_predicted_scan = np.argmax(full_predicted_scan, axis = 0)
    
    padded_full_predicted_scan = pad_or_crop_array(full_predicted_scan, padding)
    print(padded_full_predicted_scan.shape, flush=True)
    #print(np.unique(padded_full_predicted_scan), flush=True)
    padded_full_predicted_scan = map_fs_aseg_labels(padded_full_predicted_scan)
    # print(np.unique(padded_full_predicted_scan), flush=True)
    aseg = nib.Nifti1Image(np.uint16(padded_full_predicted_scan), affine=fs_affine_matrix, header = orig_header)
    aseg.header.set_data_dtype(np.uint16)
    if aseg_save_path is not None:
        if no_conform:
            save_aseg = nib_conform(aseg, orig_shape, orientation = 'RAS', order=0)
            print(nib.aff2axcodes(save_aseg.affine))
            print('aseg shape', save_aseg.get_fdata().shape)
            save_aseg = nib.Nifti1Image(np.uint16(save_aseg.get_fdata()), affine=orig_affine, header=orig_header)
            save_aseg.header.set_data_dtype(np.uint16)
            print(np.unique(save_aseg.get_fdata()), len(np.unique(save_aseg.get_fdata())), flush=True)
        else:
            save_aseg = aseg
        try:
            nib.save(save_aseg, aseg_save_path)
            print('saved aseg:', aseg_save_path, flush=True)
        except:
            print('invalid aseg dst:', aseg_save_path, flush=True)
    else:
        print("dont save aseg", flush=True)
    print('aseg done', flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return aseg, conformed_input_img, orig_header, orig_affine, orig_shape
def get_cropped_input(aseg, input_img):
    aseg_shape = aseg.shape
    valid_aseg_classes = [17, 53]
    input_aseg_masked = np.isin(aseg, valid_aseg_classes)

    #get bounding box 96 x 96 x 96
    valid_slices_x = ~np.all(input_aseg_masked == 0, axis=(1, 2)).squeeze()
    valid_slices_y = ~np.all(input_aseg_masked == 0, axis=(0, 2)).squeeze()
    valid_slices_z = ~np.all(input_aseg_masked == 0, axis=(0, 1)).squeeze()

    first_x = np.where(valid_slices_x == 1)[0][0]
    last_x = np.where(valid_slices_x == 1)[0][-1]

    first_y = np.where(valid_slices_y == 1)[0][0]
    last_y = np.where(valid_slices_y == 1)[0][-1]

    first_z = np.where(valid_slices_z == 1)[0][0]
    last_z = np.where(valid_slices_z == 1)[0][-1]


    x_pad = 96 - (last_x - first_x + 1)
    x_pad_before = x_pad//2
    x_pad_after = x_pad - x_pad_before

    valid_slices_x[first_x - x_pad_before : last_x + x_pad_after + 1] = 1

    y_pad = 96 - (last_y - first_y + 1)
    y_pad_before = y_pad//2
    y_pad_after = y_pad - y_pad_before
    
    valid_slices_y[first_y - y_pad_before : last_y + y_pad_after + 1] = 1

    z_pad = 96 - (last_z - first_z + 1)
    z_pad_before = z_pad//2
    z_pad_after = z_pad - z_pad_before

    valid_slices_z[first_z - z_pad_before : last_z + z_pad_after + 1] = 1

    cropped_img = input_img[valid_slices_x][:, valid_slices_y][:, :, valid_slices_z]
    
    padding_x = (first_x - x_pad_before, aseg_shape[0] - last_x - x_pad_after-1)
    padding_y = (first_y - y_pad_before, aseg_shape[1] - last_y - y_pad_after-1)
    padding_z = (first_z - z_pad_before, aseg_shape[2] - last_z - z_pad_after-1)
    padding = (padding_x, padding_y, padding_z)
    print(cropped_img.shape, flush=True)
    return torch.from_numpy(cropped_img.squeeze()).unsqueeze(0).unsqueeze(0), padding
def run_hsf(hsf_model, aseg, input_img, orig_shape = None, no_conform = False, orig_affine = None, hsf_save_path = '', orig_header = None, device = torch.device('cuda')):
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    fs_affine_matrix = np.array([
        [-1.0, 0.0, 0.0, 127.0],
        [0.0, 0.0, 1.0, -145.0],
        [0.0, -1.0, 0.0, 147.0],
        [0.0, 0.0, 0.0, 1.0]])
    cropped_input, padding = get_cropped_input(aseg, input_img)
    
    cropped_input = cropped_input.float().to(device)
    predicted_patch = None
    hsf_model.eval()
    with torch.no_grad():
        predicted_patch = hsf_model(cropped_input).cpu()
        
    predicted_patch = np.argmax(np.array(predicted_patch.squeeze()), axis = 0).squeeze()
    
    full_predicted_scan = pad_or_crop_array(predicted_patch, padding)
    full_predicted_scan = map_fs_hsf_labels(full_predicted_scan)
    
    seg = nib.Nifti1Image(np.uint16(full_predicted_scan), affine=fs_affine_matrix, header = orig_header)
    seg.header.set_data_dtype(np.uint16)
    
    if no_conform:
        save_seg = nib_conform(seg, orig_shape, orientation = 'RAS', order = 0)
        print(nib.aff2axcodes(save_seg.affine))
        print('hsf shape', save_seg.get_fdata().shape)
        save_seg = nib.Nifti1Image(np.uint16(save_seg.get_fdata()), affine=orig_affine, header=orig_header)
        save_seg.header.set_data_dtype(np.uint16)
        print(np.unique(save_seg.get_fdata()), len(np.unique(save_seg.get_fdata())), flush=True)
    else:
        save_seg = seg
    try:
        nib.save(save_seg, hsf_save_path)
        print('saved hsf:', hsf_save_path, flush=True)
    except:
        print('invalid hsf dst:', hsf_save_path, flush=True)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return seg


import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.smooth = smooth  # To avoid division by zero.

    def forward(self, logits, targets):
        # Apply softmax to logits to get probabilities (shape: [1, num_classes, 96, 96, 96])
        probs = F.softmax(logits, dim=1)

        # One-hot encode the targets (shape: [1, 96, 96, 96] -> [1, 96, 96, 96, num_classes])
        targets_one_hot = F.one_hot(targets, num_classes=logits.shape[1])  # Shape: [1, 96, 96, 96, num_classes]

        # Permute the target tensor to match the logits shape: [1, num_classes, 96, 96, 96]
        targets_one_hot = targets_one_hot.permute(0, 4, 1, 2, 3).float()  # Shape: [1, num_classes, 96, 96, 96]

        # Calculate intersection and union
        intersection = torch.sum(probs * targets_one_hot, dim=(2, 3, 4))
        union = torch.sum(probs, dim=(2, 3, 4)) + torch.sum(targets_one_hot, dim=(2, 3, 4))

        # Calculate Dice coefficient and return Dice loss
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()  # Return 1 - mean Dice score for loss


class CombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5, ce_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.dice_loss = DiceLoss()
        self.ce_loss = nn.CrossEntropyLoss()  # Standard cross-entropy loss
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, logits, targets):
        # Calculate Dice loss
        loss_dice = self.dice_loss(logits, targets)

        # Cross-Entropy loss doesn't require one-hot encoding, as it expects class indices
        loss_ce = self.ce_loss(logits, targets.squeeze(1).long())  # Ensure targets are in integer format (class indices)

        # Combine both losses
        return self.dice_weight * loss_dice + self.ce_weight * loss_ce




def train(model, dataloader, optimizer,  device):
    model.train()
    total_loss = 0
    criterion = CombinedLoss(dice_weight=0.5, ce_weight=0.5)
    for inputs, targets in tqdm(dataloader, desc="Training"):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        inputs = inputs.squeeze(0) 
        outputs = model(inputs)
        loss = criterion(outputs, targets.squeeze(0))
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

def validate(model, dataloader,  device):
    model.eval()
    total_loss = 0
    criterion = CombinedLoss(dice_weight=0.5, ce_weight=0.5)
    with torch.no_grad():
        for inputs, targets in tqdm(dataloader, desc="Validation"):
            inputs, targets = inputs.to(device), targets.to(device)
            inputs = inputs.squeeze(0) 
            outputs = model(inputs)
            loss = criterion(outputs, targets.squeeze(0))
            total_loss += loss.item()
    return total_loss / len(dataloader)


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = MedSegMamba(img_dim = 96,
        patch_dim = 8,
        img_ch = 1,
        output_ch = 25,
        channel_sizes = [1,32,64,128,256,1024], 
        mamba_d_state = 64, # for vss block
        num_layers = 9, #6 or 9
        vss_version = 'v5', # None for vanilla
        mlp_dropout_rate = 0, #0.1
        attn_dropout_rate = 0, #0.1
        drop_path_rate=0, #0
        ssm_expansion_factor=1,
        id = False, #TABSurfer default
        preact = False, #TABSurfer default
        maxpool = True, #TABSurfer default
        upsample = True, #TABSurfer default
        full_final_block=True,
        scan_type='scan'
        )
    # model.load_state_dict(torch.load(args.hsf_model_path, map_location=torch.device('cpu')))
    # model.to(device)
    # Load checkpoint
    checkpoint = torch.load(args.hsf_model_path, map_location=device)

    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    # Load optimizer state (must create optimizer first)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Optionally resume epoch count and loss logs
    start_epoch = checkpoint['epoch'] + 1  # resume from next epoch
    train_losses = checkpoint.get('train_losses', [])


    aseg_paths, hsf_paths, input_paths = match_files(args.aseg_dir, args.hsf_dir, args.input_dir)
    val_aseg_paths, val_hsf_paths, val_input_paths = match_files(args.val_aseg_dir, args.val_hsf_dir,args.val_input_dir)

    train_dataset = SegResDataset(aseg_paths, hsf_paths,input_paths)
    val_dataset = SegResDataset(val_aseg_paths, val_hsf_paths,val_input_paths)

    train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False)

    if args.train:
        # optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        # train_losses = []
        # val_losses = []

        # Folder to save model checkpoints
        os.makedirs("/content/drive/MyDrive/BrainAGE_data/checkpoints", exist_ok=True)


        for epoch in range(17,args.epochs):
            train_loss = train(model, train_dataloader, optimizer, device)
            # val_loss = validate(model, val_dataloader, device)

            train_losses.append(train_loss)
            # val_losses.append(val_loss)

            print(f"Epoch {epoch+1}/{args.epochs} - Train Loss: {train_loss:.4f}")

            # Save model after each epoch
            torch.save({
                  'epoch': epoch,
                  'model_state_dict': model.state_dict(),
                  'optimizer_state_dict': optimizer.state_dict(),
                  'train_losses': train_losses,
              }, f"/content/drive/MyDrive/BrainAGE_data/checkpoints/model_epoch_{epoch+1}.pt")

        # Save final model
        torch.save(model.state_dict(), args.save_path)
        print(f"\nModel saved to {args.save_path}")

        # Print loss summary
        print("\nLoss Summary:")
        print(train_losses)
        # print(val_losses)

if __name__ == '__main__':
    main()

# if __name__ == '__main__':

#     if ((args.output_aseg_path is None) and (args.output_hsf_path is None)):
#         raise Exception("must provide a path to save the aseg or hsf.")

#     torch.backends.cudnn.enabled = True
#     torch.backends.cudnn.benchmark = True
#     print(os.getpid())
#     torch.manual_seed(args.seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed(args.seed)
#     random.seed(args.seed)
#     np.random.seed(args.seed)
#     if (args.gpu_id != None) and torch.cuda.is_available():
#         torch.cuda.set_device(args.gpu_id)

#     device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
#     print(device, flush=True)
    
#     aseg_model = MedSegMamba(img_dim = 96,
#         patch_dim = 8,
#         img_ch = 1,
#         output_ch = 32,
#         channel_sizes = [1,32,64,128,256,1024], 
#         mamba_d_state = 64, # for vss block
#         num_layers = 9, #6 or 9
#         vss_version = 'v5', # None for vanilla
#         mlp_dropout_rate = 0, #0.1
#         attn_dropout_rate = 0, #0.1
#         drop_path_rate=0, #0
#         ssm_expansion_factor=1,
#         id = False, #TABSurfer default
#         preact = False, #TABSurfer default
#         maxpool = True, #TABSurfer default
#         upsample = True, #TABSurfer default
#         full_final_block=True,
#         scan_type='scan'
#         )
#     aseg_model.load_state_dict(torch.load(args.aseg_model_path, map_location=torch.device('cpu')))
#     aseg_model.to(device)
#     print('run aseg', args.aseg_model_path)
#     aseg, input_img, header, affine, shape = run_aseg(aseg_model, args.input_path, no_conform=args.no_conform, aseg_save_path = args.output_aseg_path, conformed_input_save_path = args.output_T1_path, step_size = 32, device=device)
#     del aseg_model

#     if args.output_hsf_path is None:
#         print('dont run hsf')
#     else:
#         hsf_model = MedSegMamba(img_dim = 96,
#             patch_dim = 8,
#             img_ch = 1,
#             output_ch = 25,
#             channel_sizes = [1,32,64,128,256,1024], 
#             mamba_d_state = 64, # for vss block
#             num_layers = 9, #6 or 9
#             vss_version = 'v5', # None for vanilla
#             mlp_dropout_rate = 0, #0.1
#             attn_dropout_rate = 0, #0.1
#             drop_path_rate=0, #0
#             ssm_expansion_factor=1,
#             id = False, #TABSurfer default
#             preact = False, #TABSurfer default
#             maxpool = True, #TABSurfer default
#             upsample = True, #TABSurfer default
#             full_final_block=True,
#             scan_type='scan'
#             )
#         hsf_model.load_state_dict(torch.load(args.hsf_model_path, map_location=torch.device('cpu')))
#         hsf_model.to(device)
#         print('run hsf', args.hsf_model_path)
#         hsf = run_hsf(hsf_model, aseg.get_fdata(), input_img, no_conform = args.no_conform, orig_shape = shape, orig_affine = affine, orig_header = header, hsf_save_path = args.output_hsf_path, device=device)
#         del hsf_model

#     print('done')
#     #...
        