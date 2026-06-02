# HeavyAugmentations-> https://github.com/facebookresearch/vicreg/blob/main/augmentations.py#L37

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.


from PIL import ImageOps, ImageFilter
import numpy as np
import torch
from torchvision.transforms import (
                    Compose, ToPILImage, Lambda, Resize, CenterCrop, 
                    ToTensor, Normalize, ConvertImageDtype, InterpolationMode,
                    RandomAffine, RandomRotation, RandomHorizontalFlip, 
                    RandomResizedCrop, RandomGrayscale, RandomSolarize, 
                    RandomApply, RandomChoice, ColorJitter, GaussianBlur,
                )
import PIL
from PIL import ImageFilter
import random
from src.data.oct_trasnformations import (
    DownUpSample, IntensityPerturbation, IntensityQuantization,
    CLAHE, TranslatedCenterCrop, UnsharpMasking, BrightnessAdjust, ContrastAdjust, SharpnessAdjust, GammaAdjust,
    MedianBlur, Speckler,
    BatchWrapper
)
from src.utils.enums import Augmentation, TrainingMode

def get_augmentations(cfg):
    training_mode = TrainingMode(cfg.training_mode)
    mode = Augmentation(cfg.augmentations.name)
    aug_params = cfg.augmentations.parameters

    # use two augmentations for PairwiseCELoss
    two_views = training_mode in [TrainingMode.SIMSIAM, TrainingMode.CONTRASTIVE]
    train_transform = None

    if mode == Augmentation.NORMAL:
        train_transform = NormalAugmentations(**aug_params, two_views=two_views)  
    elif mode == Augmentation.HEAVY:
        train_transform = HeavyAugmentations(**aug_params, two_views=two_views)  
    elif mode == Augmentation.OCT_NORMAL:
        train_transform = OCTNormalAugmentations(**aug_params, two_views=two_views)  
    elif mode == Augmentation.OCT_HEAVY:
        train_transform = OCTHeavyAugmentations(**aug_params, two_views=two_views)  
    else:
        raise ValueError(f"Unsupported augmentation mode: {mode}")

    test_transform = TestTransform(image_size=cfg.data.image_size, two_views=two_views)
    return train_transform, test_transform

# # classification OCT Taha
# train_transform = Compose([RandomAffine(0,(0.05,0.05),fill=0, interpolation=InterpolationMode.BILINEAR),
#                                       RandomRotation(degrees=rotation, interpolation=InterpolationMode.BILINEAR),
#                                       RandomHorizontalFlip(),
#                                       ConvertImageDtype(torch.float32),
#                                       Normalize(*NORM)])

class ZScoreNormalize:
    """
    Per-image z-normalization: (x - mean) / std
    """
    def __init__(self, eps=1e-6):
        self.eps = eps

    def __call__(self, x: torch.Tensor):
        # x shape: [C, H, W]
        mean = x.mean(dim=(1, 2), keepdim=True)
        std = x.std(dim=(1, 2), keepdim=True)
        return (x - mean) / (std + self.eps)
    
# NOTE: normalize_mean or normalize_std parameters are kept but not used.Class ZScoreNormalize used instead. Kept for consistency with GridSearch experiments.

class OCTNormalAugmentations(object):
    def __init__(self, 
                image_size: int = 224, 
                affine_rotation_degrees: float = 0.0,
                affine_translation_factor: list = [0.05, 0.05],
                affine_scale_range: list = [0.9, 1.1],
                affine_shear_degrees: float = 0.0,
                random_rotation_degrees: float = 15.0, 
                horizontal_flip_prob: float = 0.5,
                normalize_mean: list = [0.485, 0.456, 0.406],
                normalize_std: list = [0.229, 0.224, 0.225],
                two_views: bool = False,
                ):
        
        self.two_views = two_views

        self.transform = Compose([
            ToPILImage(),
            # Ensure 3 channels for ViT/DINO compatibility
            Lambda(lambda x: x.convert('RGB')), 
            # Resize to consistent input size before geometric transforms
            Resize((image_size, image_size), interpolation=InterpolationMode.BILINEAR),
            # Taha's specific geometric augmentations
            RandomAffine(
                degrees=affine_rotation_degrees, 
                translate=tuple(affine_translation_factor),
                scale=tuple(affine_scale_range),
                shear=affine_shear_degrees,
                fill=0, 
                interpolation=InterpolationMode.BILINEAR
            ),
            RandomRotation(
                degrees=random_rotation_degrees, 
                interpolation=InterpolationMode.BILINEAR
            ),
            RandomHorizontalFlip(p=horizontal_flip_prob),
            # Convert to Tensor and apply normalization
            ToTensor(),
            ZScoreNormalize()
        ])
    
    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform(sample)
        else:
            return self.transform(sample)

class NormalAugmentations:
    def __init__(
        self, 
        image_size: int = 224, 
        crop_scale: list = [0.2, 1.0],
        horizontal_flip_prob: float = 0.5,
        normalize_mean: list = [0.485, 0.456, 0.406],
        normalize_std: list = [0.229, 0.224, 0.225],
        two_views: bool = False
    ):
        self.two_views = two_views
        self.transform = Compose([
            ToPILImage(),
            Lambda(lambda x: x.convert('RGB')),
            RandomResizedCrop(
                image_size,
                scale=tuple(crop_scale),
                interpolation=InterpolationMode.BICUBIC,
                ratio=(1.0, 1.0)
            ),
            RandomHorizontalFlip(p=horizontal_flip_prob),
            ToTensor(),
            ZScoreNormalize(),
        ])
    
    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform(sample)
        return self.transform(sample)


class GaussianBlurProbabilistic(object):
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if np.random.rand() < self.p:
            sigma = np.random.rand() * 1.9 + 0.1
            return img.filter(ImageFilter.GaussianBlur(sigma))
        else:
            return img


class Solarization(object):
    def __init__(self, p):
        self.p = p

    def __call__(self, img):
        if np.random.rand() < self.p:
            return ImageOps.solarize(img)
        else:
            return img

class HeavyAugmentations:
    def __init__(
        self, 
        image_size: int = 224, 
        crop_scale: list = [0.5, 1.0],
        horizontal_flip_prob: float = 0.5,
        color_jitter_prob: float = 0.8,
        brightness: float = 0.4,
        contrast: float = 0.4,
        saturation: float = 0.2,
        hue: float = 0.1,
        grayscale_prob: float = 0.2,
        gaussian_blur_prob: float = 1.0,
        gaussian_blur_prob_prime: float = 0.1,
        solarization_prob: float = 0.0,
        solarization_prob_prime: float = 0.2,
        normalize_mean: list = [0.485, 0.456, 0.406],
        normalize_std: list = [0.229, 0.224, 0.225],
        two_views: bool = False
    ):
        self.two_views = two_views
        
        # Base shared transforms
        shared = [
            ToPILImage(),
            Lambda(lambda x: x.convert('RGB')),
            RandomResizedCrop(image_size, scale=tuple(crop_scale), interpolation=InterpolationMode.BICUBIC, ratio=(1.0, 1.0)),
            RandomHorizontalFlip(p=horizontal_flip_prob),
            RandomApply([ColorJitter(brightness, contrast, saturation, hue)], p=color_jitter_prob),
            RandomGrayscale(p=grayscale_prob),
        ]

        self.transform = Compose(shared + [
            GaussianBlurProbabilistic(p=gaussian_blur_prob),
            Solarization(p=solarization_prob),
            ToTensor(),
            ZScoreNormalize(),
        ])
        
        self.transform_prime = Compose(shared + [
            GaussianBlurProbabilistic(p=gaussian_blur_prob_prime),
            Solarization(p=solarization_prob_prime),
            ToTensor(),
            ZScoreNormalize(),
        ])

    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform_prime(sample)
        return self.transform(sample)
    
class TestTransform:
    def __init__(self, 
                image_size: int = 224, 
                normalize_mean: list = [0.485, 0.456, 0.406],
                normalize_std: list = [0.229, 0.224, 0.225],
                two_views: bool = False):
        
        self.two_views = two_views
        # Resize to 256 then center crop to 224
        resize_dim = int((256 / 224) * image_size)

        self.transform = Compose([
            ToPILImage(),
            Lambda(lambda x: x.convert('RGB')),
            Resize(resize_dim, interpolation=InterpolationMode.BICUBIC),
            CenterCrop(image_size),
            ToTensor(),
            ZScoreNormalize(),
        ])

    def __call__(self, sample):
        return (self.transform(sample), self.transform(sample)) if self.two_views else self.transform(sample)

class OCTHeavyAugmentations:
    def __init__(
        self,
        image_size: int = 224,
        two_views: bool = False,
        # Geometric & Cropping
        crop_horiz_translation: float = 0.2,
        crop_vert_translation: float = 0.2,
        crop_prob_translation: float = 1.0,
        crop_resized_scale: list = [0.2, 1.0],
        crop_weights: list = [0.2, 0.8],
        # Sharpness
        sharp_unsharp_kernelsize: int=5,
        sharp_unsharp_sigma: list = [0.1, 2.0],
        sharp_unsharp_prob: float = 0.2,
        sharp_adjust_min: float = 0.5,
        sharp_adjust_max: float = 1.5,
        sharp_adjust_prob: float = 0.2,
        sharp_weights: list = [0.6, 0.4],
        # Blur
        blur_median_kernelsize: int = 5,
        blur_median_prob: float = 0.0,
        blur_gaus_kernelsize: int = 5,
        blur_gaussian_sigma: list = [0.1, 2.0],
        blur_scale_factor: float = 0.5,
        blur_downup_prob: float = 0.0,
        blur_weights: list = [1.0, 0.0, 0.0], # [Median, Gaussian, DownUp]
        # Histogram
        hist_num_bits: int = 6,
        hist_quant_prob: float = 0.2,
        hist_clahe_gridsize: list = [4, 8, 16],
        hist_clahe_limit_min: int = 1, 
        hist_clahe_limit_max: int = 8,
        hist_clahe_prob: float = 0.2,
        hist_weights: list = [1.0, 1.0],
        # Noise (Speckle)
        shape_param_min: int = 1,
        shape_param_max: int = 3,
        speckle_scale_param_min: float = 0.1,
        speckle_scale_param_max: float = 0.3,
        speckle_depth_factor_min: int = 1,
        speckle_depth_factor_max: int = 2,
        speckle_intensity_factor_min: float = 0.8,
        speckle_intensity_factor_max: float = 1.1,
        speckle_prob: float = 0.1,
        # Color & Intensity Adjustments
        flip_prob: float = 0.5,
        brightness_factor_min: float = 0.5,
        brightness_factor_max: float = 1.5,
        brightness_prob: float = 0.25,
        contrast_factor_min: float = 0.5,
        contrast_factor_max: float = 1.5,
        contrast_prob: float = 0.25,
        intensity_scale: list = [0.9, 1.1],
        intensity_shift: list = [-0.1, 0.1],
        intensity_prob: float = 0.25,
        gamma_factor_min: float = 0.5,
        gamma_factor_max: float = 1.5,
        gamma_prob: float = 0.2,
        solarize_threshold: float = 0.42,
        solarize_prob: float = 0.3,
        # Normalization
        norm_mean: float = 0.485,
        norm_std: float = 0.229
    ):
        self.two_views = two_views
               
        # Geometric & Cropping
        crop_chooser = RandomChoice([
            TranslatedCenterCrop(size=image_size, horiz_translation=crop_horiz_translation, 
                                 vert_translation=crop_vert_translation, prob=crop_prob_translation),
            RandomResizedCrop(size=image_size, scale=tuple(crop_resized_scale), antialias=True, ratio=(1.0, 1.0))
        ], p=crop_weights)

        # Sharpness
        sharpener_chooser = RandomChoice([
            BatchWrapper(UnsharpMasking(kernel_size=sharp_unsharp_kernelsize,
                                        sigma=tuple(sharp_unsharp_sigma),
                                        border_pad='reflect',
                                        prob=sharp_unsharp_prob)
                                        ),

            SharpnessAdjust(sharpness_factor_min=sharp_adjust_min,
                            sharpness_factor_max=sharp_adjust_max,
                            prob=sharp_adjust_prob)],
            
            p=sharp_weights)
        
        # Blur
        blur_chooser = RandomChoice([
            BatchWrapper(MedianBlur(kernel_size=blur_median_kernelsize,
                                    prob=blur_median_prob)),
            GaussianBlur(kernel_size=blur_gaus_kernelsize,
                            sigma=tuple(blur_gaussian_sigma)),
            BatchWrapper(DownUpSample(scale_factor=blur_scale_factor,
                                      prob=blur_downup_prob))],
            p=blur_weights)

        # Histogram
        histogram_chooser = RandomChoice([
            IntensityQuantization(num_bits=hist_num_bits, prob=hist_quant_prob),
            BatchWrapper(CLAHE(grid_size=hist_clahe_gridsize, clip_limit_min=hist_clahe_limit_min, 
                               clip_limit_max=hist_clahe_limit_max, prob=hist_clahe_prob))
        ], p=hist_weights)

        # Noise
        speckle = BatchWrapper(Speckler(
            shape_param_min=shape_param_min, shape_param_max=shape_param_max,
            scale_param_min=speckle_scale_param_min, scale_param_max=speckle_scale_param_max,
            depth_factor_min=speckle_depth_factor_min, depth_factor_max=speckle_depth_factor_max,
            intensity_factor_min=speckle_intensity_factor_min, intensity_factor_max=speckle_intensity_factor_max,
            prob=speckle_prob
        ))
        
        self.transform = Compose([
            ToPILImage(),
            Lambda(lambda x: x.convert('RGB')),
            ToTensor(),
            crop_chooser,
            RandomHorizontalFlip(p=flip_prob),
            sharpener_chooser,
            speckle,
            blur_chooser,
            histogram_chooser,
            BrightnessAdjust(brightness_factor_min=brightness_factor_min, brightness_factor_max=brightness_factor_max, prob=brightness_prob),
            ContrastAdjust(contrast_factor_min=contrast_factor_min, contrast_factor_max=contrast_factor_max, prob=contrast_prob),
            IntensityPerturbation(scale=tuple(intensity_scale), shift=tuple(intensity_shift), prob=intensity_prob),
            RandomSolarize(threshold=solarize_threshold, p=solarize_prob),
            GammaAdjust(gamma_factor_min=gamma_factor_min, gamma_factor_max=gamma_factor_max, prob=gamma_prob),
            ZScoreNormalize(),
            ConvertImageDtype(torch.float32)
        ])

    def __call__(self, sample):
        if self.two_views:
            return self.transform(sample), self.transform(sample)
        return self.transform(sample)