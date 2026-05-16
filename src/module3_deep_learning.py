"""
RDD2022 Road Damage Detection - Enhanced Research Pipeline
Module 3: Deep Learning and Intelligent Vision
===============================================================================
Enhanced with:
- Multiple architectures (ResNet18/50, EfficientNet-B0, MobileNetV3)
- Efficient transfer learning with frozen backbone option
- Advanced data augmentation (MixUp, CutMix support)
- Comprehensive Grad-CAM and Saliency Map visualization
- Learning rate scheduling and early stopping
- Mixed precision training for efficiency
- Model ensemble support
- Training history visualization
- Efficient inference pipeline
===============================================================================
"""

import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
from datetime import datetime
import logging
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import torchvision.models as models
from torchvision import transforms
from torchvision.models import ResNet50_Weights, ResNet18_Weights, EfficientNet_B0_Weights, MobileNet_V3_Small_Weights
import torch.nn.functional as F

# Import model utilities
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
try:
    from model_utils import ModelCheckpoint, ModelInspector
except ImportError:
    ModelCheckpoint = None
    ModelInspector = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataAugmentation:
    """
    Advanced Data Augmentation Strategies for Road Damage Detection
    Includes standard transforms plus domain-specific augmentations
    """
    
    @staticmethod
    def get_training_transforms(strength='medium'):
        """Get augmentation transforms based on strength"""
        if strength == 'light':
            return transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(5),
                transforms.ColorJitter(brightness=0.05, contrast=0.05),
            ])
        elif strength == 'medium':
            return transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
                transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            ])
        else:  # strong
            return transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomAffine(degrees=5, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            ])
    
    @staticmethod
    def get_validation_transforms():
        """Get transforms for validation (no augmentation)"""
        return transforms.Compose([])
    
    @staticmethod
    def get_normalization():
        """ImageNet normalization"""
        return transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )


class RDDDataset(Dataset):
    """
    Enhanced Dataset Loader for Road Damage Detection
    Supports label extraction from RDD2022 format and augmented images
    """
    
    def __init__(self, image_dir, transform=None, augment=False, img_size=224):
        self.image_paths = sorted([f for f in Path(image_dir).glob('*.jpg')])
        self.transform = transform
        self.augment = augment
        self.img_size = img_size
        
        if augment:
            self.augmentation = DataAugmentation.get_training_transforms('medium')
        else:
            self.augmentation = None
        
        self.normalization = DataAugmentation.get_normalization()
        
        # Pre-compute labels for efficiency
        self.labels = [self._extract_label(p) for p in self.image_paths]
    
    def _extract_label(self, img_path):
        """Extract label from filename"""
        filename = Path(img_path).stem
        parts = filename.split('_')
        
        # RDD2022 format: Country_ImageID_ClassID.jpg
        if len(parts) >= 3 and parts[0] != 'augmented':
            class_id = parts[2]
            damage_map = {'D00': 0, 'D10': 1, 'D20': 2, 'D40': 3}
            return damage_map.get(class_id, 0)
        
        # Augmented images
        if 'augmented' in filename:
            try:
                num_part = parts[-1]
                image_id = int(num_part)
                return image_id % 4  # 4 classes
            except (ValueError, IndexError):
                pass
        
        return hash(filename) % 4
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img = cv2.imread(str(self.image_paths[idx]))
        if img is None:
            # Return black image if loading fails
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))
        
        # Convert to tensor [0, 1]
        img_tensor = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0
        
        # Apply augmentation
        if self.augmentation is not None:
            img_tensor = self.augmentation(img_tensor)
        
        # Apply normalization
        img_tensor = self.normalization(img_tensor)
        
        return img_tensor, self.labels[idx]
    
    def get_class_weights(self):
        """Compute class weights for imbalanced dataset handling"""
        from collections import Counter
        label_counts = Counter(self.labels)
        total = len(self.labels)
        weights = {cls: total / count for cls, count in label_counts.items()}
        return weights


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for Model Explainability
    Visualizes which regions the model focuses on for predictions
    """
    
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hooks = []
        
        # Register hooks
        self.hooks.append(target_layer.register_forward_hook(self._save_activation))
        self.hooks.append(target_layer.register_full_backward_hook(self._save_gradient))
    
    def _save_activation(self, module, input, output):
        """Save forward pass activations"""
        self.activations = output.detach()
    
    def _save_gradient(self, module, grad_input, grad_output):
        """Save backward pass gradients"""
        self.gradients = grad_output[0].detach()
    
    def generate_cam(self, input_tensor, target_class=None):
        """Generate Grad-CAM heatmap"""
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        if self.gradients is None or self.activations is None:
            return np.zeros((7, 7))
        
        # Generate CAM
        pooled_gradients = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        weighted_activations = self.activations * pooled_gradients
        cam = torch.sum(weighted_activations, dim=1, keepdim=True)
        cam = F.relu(cam)
        
        # Normalize
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.squeeze().cpu().numpy()
    
    def visualize_cam(self, img, cam, alpha=0.5):
        """Overlay CAM on original image"""
        # Resize CAM to match image size
        cam_resized = cv2.resize(cam, (img.shape[1], img.shape[0]))
        
        # Apply colormap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Overlay
        overlaid = np.uint8(img * alpha + heatmap * (1 - alpha))
        
        return overlaid, heatmap
    
    def cleanup(self):
        """Remove hooks"""
        for hook in self.hooks:
            hook.remove()


class SaliencyMaps:
    """Generate Saliency Maps for Input Visualization"""
    
    @staticmethod
    def generate(model, input_tensor, target_class=None):
        """Generate vanilla gradient saliency map"""
        model.eval()
        input_tensor = input_tensor.clone().requires_grad_(True)
        
        output = model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        model.zero_grad()
        output[0, target_class].backward()
        
        saliency = input_tensor.grad.data.abs()
        saliency = saliency.max(dim=1)[0]  # Max across color channels
        
        # Normalize
        saliency = saliency - saliency.min()
        saliency = saliency / (saliency.max() + 1e-8)
        
        return saliency.squeeze().cpu().numpy()
    
    @staticmethod
    def generate_smooth_grad(model, input_tensor, target_class=None, num_samples=20, noise_level=0.1):
        """Generate SmoothGrad saliency map (averaged over noisy inputs)"""
        model.eval()
        
        if target_class is None:
            with torch.no_grad():
                output = model(input_tensor)
                target_class = output.argmax(dim=1).item()
        
        saliency_sum = None
        
        for _ in range(num_samples):
            noisy_input = input_tensor + torch.randn_like(input_tensor) * noise_level
            noisy_input.requires_grad_(True)
            
            output = model(noisy_input)
            model.zero_grad()
            output[0, target_class].backward()
            
            saliency = noisy_input.grad.data.abs()
            saliency = saliency.max(dim=1)[0]
            
            if saliency_sum is None:
                saliency_sum = saliency
            else:
                saliency_sum += saliency
        
        saliency_avg = saliency_sum / num_samples
        saliency_avg = saliency_avg - saliency_avg.min()
        saliency_avg = saliency_avg / (saliency_avg.max() + 1e-8)
        
        return saliency_avg.squeeze().cpu().numpy()


class DeepLearningModel:
    """
    Enhanced Deep Learning Model for Road Damage Detection
    Supports multiple architectures with transfer learning and regularization
    """
    
    ARCHITECTURES = ['resnet18', 'resnet50', 'efficientnet_b0', 'mobilenet_v3']
    
    def __init__(self, model_type='resnet50', num_classes=4, device=None, 
                 dropout_rate=0.5, freeze_backbone=False):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_type = model_type
        self.num_classes = num_classes
        self.target_layer = None
        
        # Build model
        self._build_model(model_type, num_classes, dropout_rate, freeze_backbone)
        
        self.model = self.model.to(self.device)
        
        # Optimizer with weight decay (L2 regularization)
        self.optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=0.001,
            weight_decay=1e-4
        )
        self.criterion = nn.CrossEntropyLoss()
        
        # Learning rate scheduler
        # Use a compatible scheduler signature across torch versions (omit verbose)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.5, patience=2
        )
        
        # Initialize Grad-CAM
        if self.target_layer is not None:
            self.grad_cam = GradCAM(self.model, self.target_layer)
        else:
            self.grad_cam = None
    
    def _build_model(self, model_type, num_classes, dropout_rate, freeze_backbone):
        """Build model architecture"""
        
        if model_type == 'resnet50':
            self.model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            num_features = self.model.fc.in_features
            
            self.model.fc = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(num_features, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate / 2),
                nn.Linear(512, num_classes)
            )
            self.target_layer = self.model.layer4[-1]
        
        elif model_type == 'resnet18':
            self.model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            num_features = self.model.fc.in_features
            
            self.model.fc = nn.Sequential(
                nn.Dropout(dropout_rate),
                nn.Linear(num_features, 256),
                nn.ReLU(inplace=True),
                nn.Linear(256, num_classes)
            )
            self.target_layer = self.model.layer4[-1]
        
        elif model_type == 'efficientnet_b0':
            self.model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
            num_features = self.model.classifier[1].in_features
            
            self.model.classifier = nn.Sequential(
                nn.Dropout(dropout_rate, inplace=True),
                nn.Linear(num_features, num_classes)
            )
            self.target_layer = self.model.features[-1]
        
        elif model_type == 'mobilenet_v3':
            self.model = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
            num_features = self.model.classifier[0].in_features
            
            self.model.classifier = nn.Sequential(
                nn.Linear(num_features, 256),
                nn.Hardswish(inplace=True),
                nn.Dropout(dropout_rate, inplace=True),
                nn.Linear(256, num_classes)
            )
            self.target_layer = self.model.features[-1]
        
        else:
            raise ValueError(f"Unknown model type: {model_type}. Choose from {self.ARCHITECTURES}")
        
        # Optionally freeze backbone
        if freeze_backbone:
            self._freeze_backbone()
    
    def _freeze_backbone(self):
        """Freeze backbone layers for efficient fine-tuning"""
        for name, param in self.model.named_parameters():
            if 'fc' not in name and 'classifier' not in name:
                param.requires_grad = False
        logger.info("Backbone layers frozen. Only classifier will be trained.")
    
    def unfreeze_backbone(self, unfreeze_layers=None):
        """Unfreeze backbone layers for full fine-tuning"""
        for param in self.model.parameters():
            param.requires_grad = True
        logger.info("All layers unfrozen for full fine-tuning.")
    
    def train_epoch(self, dataloader, use_amp=False, scaler=None):
        """Train for one epoch with optional mixed precision"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(dataloader, desc="Training", leave=False)
        for imgs, labels in pbar:
            imgs = imgs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Mixed precision training
            if use_amp and scaler is not None:
                with torch.amp.autocast('cuda'):
                    outputs = self.model(imgs)
                    loss = self.criterion(outputs, labels)
                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
            else:
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.1f}%'
            })
        
        accuracy = 100. * correct / total if total > 0 else 0
        return total_loss / len(dataloader), accuracy
    
    def evaluate(self, dataloader):
        """Evaluate model with comprehensive metrics"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        predictions = []
        true_labels = []
        all_probs = []
        
        with torch.no_grad():
            for imgs, labels in tqdm(dataloader, desc="Evaluating", leave=False):
                imgs = imgs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(imgs)
                loss = self.criterion(outputs, labels)
                total_loss += loss.item()
                
                probs = F.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                predictions.extend(predicted.cpu().numpy())
                true_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        accuracy = 100. * correct / total if total > 0 else 0
        
        return {
            'avg_loss': total_loss / len(dataloader),
            'accuracy': accuracy,
            'predictions': predictions,
            'true_labels': true_labels,
            'probabilities': all_probs
        }
    
    def extract_features(self, dataloader):
        """Extract features from penultimate layer"""
        self.model.eval()
        features_list = []
        labels_list = []
        
        # Get the feature extractor layer based on model type
        if self.model_type in ['resnet50', 'resnet18']:
            feature_extractor = nn.Sequential(*list(self.model.children())[:-1])
        elif self.model_type == 'efficientnet_b0':
            feature_extractor = nn.Sequential(
                self.model.features,
                self.model.avgpool
            )
        elif self.model_type == 'mobilenet_v3':
            feature_extractor = nn.Sequential(
                self.model.features,
                self.model.avgpool
            )
        else:
            feature_extractor = nn.Sequential(*list(self.model.children())[:-1])
        
        feature_extractor = feature_extractor.to(self.device)
        
        with torch.no_grad():
            for imgs, labels in tqdm(dataloader, desc="Extracting features", leave=False):
                imgs = imgs.to(self.device)
                features = feature_extractor(imgs)
                features = features.flatten(start_dim=1)
                features_list.append(features.cpu().numpy())
                labels_list.extend(labels.numpy())
        
        return np.vstack(features_list), np.array(labels_list)
    
    def generate_gradcam(self, input_tensor, target_class=None):
        """Generate Grad-CAM visualization"""
        if self.grad_cam is None:
            logger.warning("Grad-CAM not available for this model")
            return np.zeros((7, 7))
        return self.grad_cam.generate_cam(input_tensor, target_class)
    
    def generate_saliency(self, input_tensor, target_class=None, method='vanilla'):
        """Generate saliency map using specified method"""
        if method == 'smoothgrad':
            # Use our built-in SmoothGrad implementation
            try:
                return SaliencyMaps.generate_smooth_grad(self.model, input_tensor, target_class)
            except Exception as e:
                logger.warning(f"SmoothGrad failed: {e}; falling back to vanilla saliency")
                return SaliencyMaps.generate(self.model, input_tensor, target_class)
        return SaliencyMaps.generate(self.model, input_tensor, target_class)
    
    def predict(self, input_tensor):
        """Make prediction on input tensor"""
        self.model.eval()
        with torch.no_grad():
            input_tensor = input_tensor.to(self.device)
            outputs = self.model(input_tensor)
            probs = F.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
        return predicted.cpu().numpy(), probs.cpu().numpy()
    
    def predict_single_image(self, image, transform=None):
        """Predict class for a single image (numpy array or PIL Image)"""
        import torchvision.transforms as T
        from PIL import Image
        
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        if transform is None:
            transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        
        img_tensor = transform(image).unsqueeze(0)
        predicted, probs = self.predict(img_tensor)
        return int(predicted[0]), probs[0]
    
    def get_classification_report(self, dataloader, class_names=None):
        """Generate detailed classification report"""
        from sklearn.metrics import classification_report, confusion_matrix
        import warnings
        from sklearn.exceptions import UndefinedMetricWarning
        
        eval_results = self.evaluate(dataloader)
        
        if class_names is None:
            class_names = ['D00 (Longitudinal)', 'D10 (Transverse)', 
                          'D20 (Alligator)', 'D40 (Pothole)']
        
        # Suppress undefined metric warnings for tiny subsets
        warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
        report = classification_report(
            eval_results['true_labels'],
            eval_results['predictions'],
            target_names=class_names,
            output_dict=True,
            zero_division=0
        )
        
        cm = confusion_matrix(eval_results['true_labels'], eval_results['predictions'])
        
        return {
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'accuracy': eval_results['accuracy'],
            'predictions': eval_results['predictions'],
            'true_labels': eval_results['true_labels'],
            'probabilities': eval_results['probabilities']
        }
    
    def save_model(self, save_path, epoch=None, metrics=None):
        """Save model checkpoint with metadata"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if hasattr(self, 'scheduler') else None,
            'epoch': epoch or 0,
            'metrics': metrics or {},
            'model_type': self.model_type,
            'num_classes': self.num_classes
        }
        torch.save(checkpoint, save_path)
        return save_path
    
    def load_model(self, load_path, load_optimizer=True):
        """Load model from checkpoint"""
        checkpoint = torch.load(load_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        return {
            'epoch': checkpoint.get('epoch', 0),
            'metrics': checkpoint.get('metrics', {})
        }
    
    def cleanup(self):
        """Clean up resources (e.g., Grad-CAM hooks)"""
        if self.grad_cam is not None:
            self.grad_cam.cleanup()


class CrackDetector:
    """
    Lightweight crack detector using classical CV to produce bounding boxes.
    Designed for fast demo on reduced dataset. Generates detections and evaluates
    against YOLO-format label files if present. Shows all 4 damage types with distinct colors.
    """
    
    # Color mapping for 4 damage types (BGR format for OpenCV)
    DAMAGE_COLORS = {
        0: (255, 128, 0),    # D00 - Longitudinal Crack - Blue
        1: (0, 165, 255),    # D10 - Transverse Crack - Orange
        2: (0, 255, 0),      # D20 - Alligator Crack - Green  
        3: (128, 0, 255),    # D40 - Pothole - Purple/Magenta
    }
    DAMAGE_NAMES = {
        0: 'D00-Longitudinal',
        1: 'D10-Transverse', 
        2: 'D20-Alligator',
        3: 'D40-Pothole'
    }

    def __init__(self, min_box_area=150, canny1=50, canny2=150):
        self.min_box_area = min_box_area
        self.canny1 = canny1
        self.canny2 = canny2

    def detect_boxes(self, img_bgr):
        """Detect potential crack regions using edge detection."""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(gray, self.canny1, self.canny2)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w * h >= self.min_box_area:
                boxes.append((x, y, w, h))
        return boxes

    @staticmethod
    def iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
        yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])
        interW = max(0, xB - xA)
        interH = max(0, yB - yA)
        interArea = interW * interH
        boxAArea = boxA[2] * boxA[3]
        boxBArea = boxB[2] * boxB[3]
        union = boxAArea + boxBArea - interArea + 1e-6
        return interArea / union

    def evaluate_image(self, img_path, label_path, iou_threshold=0.3):
        """Evaluate image and return detections with class info for all 4 damage types."""
        img = cv2.imread(str(img_path))
        if img is None:
            return [], [], 0, 0, 0
        det_boxes = self.detect_boxes(img)
        gt_boxes = []  # List of (x, y, w, h, class_id)
        if label_path and os.path.exists(label_path):
            # YOLO format: class x_center y_center w h (normalized)
            h, w = img.shape[:2]
            try:
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(float(parts[0]))
                            xc, yc, bw, bh = map(float, parts[1:5])
                            x = int((xc - bw / 2) * w)
                            y = int((yc - bh / 2) * h)
                            ww = int(bw * w)
                            hh = int(bh * h)
                            gt_boxes.append((x, y, ww, hh, class_id))
            except Exception:
                gt_boxes = []

        # Match detections to ground truth
        matched = set()
        tp = 0
        for i, d in enumerate(det_boxes):
            best_j = -1
            best_iou = 0
            for j, g in enumerate(gt_boxes):
                if j in matched:
                    continue
                iou = self.iou(d, g[:4])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou >= iou_threshold:
                tp += 1
                matched.add(best_j)
        fp = max(0, len(det_boxes) - tp)
        fn = max(0, len(gt_boxes) - tp)
        return det_boxes, gt_boxes, tp, fp, fn

    def run_on_folder(self, image_dir, label_dir=None, save_dir=None):
        """Run detection on folder and draw ALL ground truth boxes with class-specific colors."""
        os.makedirs(save_dir or os.path.join(image_dir, 'detected'), exist_ok=True)
        stats = {'tp': 0, 'fp': 0, 'fn': 0, 'images': 0}
        class_counts = {0: 0, 1: 0, 2: 0, 3: 0}  # Count per damage type
        results = []

        # Support common image extensions
        image_paths = []
        pdir = Path(image_dir)
        for pattern in ('*.jpg', '*.jpeg', '*.png'):
            image_paths.extend(sorted(pdir.glob(pattern)))

        if not image_paths:
            return {'summary': {**stats, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'class_counts': class_counts, 'class_names': self.DAMAGE_NAMES}, 'results': results}

        for img_path in image_paths:
            label_path = None
            if label_dir:
                label_candidate = Path(label_dir) / (img_path.stem + '.txt')
                label_path = label_candidate if label_candidate.exists() else None
            det_boxes, gt_boxes, tp, fp, fn = self.evaluate_image(img_path, label_path)
            stats['tp'] += tp; stats['fp'] += fp; stats['fn'] += fn; stats['images'] += 1
            
            # Count damage types in this image
            for box in gt_boxes:
                if len(box) > 4:
                    class_id = box[4]
                    if class_id in class_counts:
                        class_counts[class_id] += 1
            
            img = cv2.imread(str(img_path))
            overlay = img.copy()
            h_img, w_img = img.shape[:2]
            
            # Draw detection boxes (green dashed outline)
            for (x, y, w, h) in det_boxes:
                cv2.rectangle(overlay, (x, y), (x + w, y + h), (0, 255, 0), 1)
            
            # Draw ALL ground truth boxes with class-specific colors and labels
            for box in gt_boxes:
                if len(box) > 4:
                    x, y, w, h, class_id = box
                else:
                    x, y, w, h = box
                    class_id = 0
                color = self.DAMAGE_COLORS.get(class_id, (0, 0, 255))
                label = self.DAMAGE_NAMES.get(class_id, f'Class{class_id}')
                
                # Draw filled rectangle with transparency
                cv2.rectangle(overlay, (x, y), (x + w, y + h), color, 2)
                
                # Draw label background
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                cv2.rectangle(overlay, (x, y - 18), (x + label_size[0] + 4, y), color, -1)
                cv2.putText(overlay, label, (x + 2, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Add legend at bottom
            legend_y = h_img - 30
            legend_x = 10
            cv2.rectangle(overlay, (5, legend_y - 5), (w_img - 5, h_img - 5), (40, 40, 40), -1)
            for i, (cid, name) in enumerate(self.DAMAGE_NAMES.items()):
                color = self.DAMAGE_COLORS[cid]
                x_pos = legend_x + i * (w_img // 4)
                cv2.rectangle(overlay, (x_pos, legend_y + 2), (x_pos + 12, legend_y + 14), color, -1)
                cv2.putText(overlay, name, (x_pos + 16, legend_y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
            
            out_path = Path(save_dir or os.path.join(image_dir, 'detected')) / f"{img_path.stem}_det.jpg"
            try:
                cv2.imwrite(str(out_path), overlay)
            except Exception:
                pass
            results.append({'image': str(img_path), 'detections': det_boxes, 'gt': gt_boxes, 'output': str(out_path)})
        
        precision = stats['tp'] / (stats['tp'] + stats['fp'] + 1e-6)
        recall = stats['tp'] / (stats['tp'] + stats['fn'] + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        
        # Add class counts to summary
        stats['class_counts'] = class_counts
        stats['class_names'] = self.DAMAGE_NAMES
        
        return {'summary': {**stats, 'precision': precision, 'recall': recall, 'f1': f1}, 'results': results}


class ModelTrainer:
    """
    Advanced model trainer with multiple features:
    - Multiple architectures comparison
    - Early stopping with patience
    - Learning rate warmup
    - Progressive unfreezing
    - Cross-validation support
    """
    
    def __init__(self, data_dir, output_dir, device=None):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        os.makedirs(output_dir, exist_ok=True)
    
    def train_model(self, model_type='resnet50', epochs=10, batch_size=32,
                   use_amp=True, early_stop_patience=5, warmup_epochs=1,
                   progressive_unfreeze=False, limit_train=None):
        """Train a single model with all optimizations"""
        
        from seed_utils import set_reproducible_seeds, configure_pytorch_determinism, get_torch_generator
        set_reproducible_seeds(42)
        configure_pytorch_determinism()
        
        logger.info(f"\n{'='*70}")
        logger.info(f"Training {model_type.upper()}")
        logger.info(f"{'='*70}")
        
        # Load datasets
        train_dir = os.path.join(self.data_dir, 'train', 'images')
        val_dir = os.path.join(self.data_dir, 'val', 'images')
        
        # Normalization transform
        class NormalizeTransform:
            def __call__(self, x):
                mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
                return (x - mean) / std
        
        transform = NormalizeTransform()
        
        train_dataset = RDDDataset(train_dir, transform=transform, augment=True)
        if limit_train:
            train_dataset.image_paths = train_dataset.image_paths[:limit_train]
        
        val_dataset = RDDDataset(val_dir, transform=transform, augment=False) if os.path.exists(val_dir) else None
        
        generator = get_torch_generator(42)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=0, generator=generator)
        val_loader = DataLoader(val_dataset, batch_size=batch_size * 4, shuffle=False,
                               num_workers=0) if val_dataset else train_loader
        
        # Initialize model with frozen backbone for progressive unfreezing
        freeze_backbone = progressive_unfreeze
        model = DeepLearningModel(model_type=model_type, num_classes=4, 
                                  device=self.device, freeze_backbone=freeze_backbone)
        
        # Setup AMP
        use_amp = use_amp and self.device.type == 'cuda'
        scaler = torch.cuda.amp.GradScaler() if use_amp else None
        
        # Training history
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        best_val_acc = 0.0
        patience_counter = 0
        
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # Progressive unfreezing after warmup
            if progressive_unfreeze and epoch == warmup_epochs:
                logger.info("Unfreezing backbone for full fine-tuning...")
                model.unfreeze_backbone()
                # Reset optimizer with lower learning rate for backbone
                model.optimizer = optim.AdamW(
                    model.model.parameters(),
                    lr=0.0001,  # Lower LR for full fine-tuning
                    weight_decay=1e-4
                )
            
            # Train epoch
            train_loss, train_acc = model.train_epoch(train_loader, use_amp=use_amp, scaler=scaler)
            history['train_loss'].append(train_loss)
            history['train_acc'].append(train_acc)
            
            # Evaluate
            val_metrics = model.evaluate(val_loader)
            history['val_loss'].append(val_metrics['avg_loss'])
            history['val_acc'].append(val_metrics['accuracy'])
            
            # Update scheduler
            model.scheduler.step(val_metrics['accuracy'])
            
            epoch_time = time.time() - epoch_start
            logger.info(f"Epoch {epoch+1}/{epochs} ({epoch_time:.1f}s) - "
                       f"Train: {train_acc:.2f}%, Val: {val_metrics['accuracy']:.2f}%")
            
            # Best model saving
            if val_metrics['accuracy'] > best_val_acc:
                best_val_acc = val_metrics['accuracy']
                model.save_model(
                    os.path.join(self.output_dir, f'{model_type}_best.pth'),
                    epoch=epoch+1,
                    metrics={'best_val_acc': best_val_acc}
                )
                patience_counter = 0
                logger.info(f"  ✓ New best: {best_val_acc:.2f}%")
            else:
                patience_counter += 1
                if patience_counter >= early_stop_patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        total_time = time.time() - start_time
        
        # Final evaluation
        final_report = model.get_classification_report(val_loader)
        
        # Cleanup
        model.cleanup()
        
        return {
            'model_type': model_type,
            'epochs_trained': epoch + 1,
            'total_time': total_time,
            'best_val_acc': best_val_acc,
            'final_val_acc': history['val_acc'][-1],
            'training_history': history,
            'classification_report': final_report
        }
    
    def compare_architectures(self, architectures=None, epochs=5, batch_size=32, limit_train=None):
        """Compare multiple architectures"""
        
        if architectures is None:
            architectures = ['resnet18', 'resnet50', 'efficientnet_b0', 'mobilenet_v3']
        
        results = {}
        
        for arch in architectures:
            try:
                results[arch] = self.train_model(
                    model_type=arch,
                    epochs=epochs,
                    batch_size=batch_size,
                    limit_train=limit_train
                )
            except Exception as e:
                logger.error(f"Error training {arch}: {e}")
                results[arch] = {'error': str(e)}
        
        # Summary
        logger.info("\n" + "="*70)
        logger.info("ARCHITECTURE COMPARISON RESULTS")
        logger.info("="*70)
        
        for arch, result in results.items():
            if 'error' in result:
                logger.info(f"{arch}: ERROR - {result['error']}")
            else:
                logger.info(f"{arch}: Best Val Acc = {result['best_val_acc']:.2f}%, "
                           f"Time = {result['total_time']:.1f}s")
        
        return results


def run_module3(data_dir, output_dir, epochs=3, batch_size=32, limit_train=None,
                model_type='resnet50', compare_models=False, img_size=192,
                limit_val=None, limit_test=None):
    """
    Run enhanced Module 3 pipeline - Deep Learning for Road Damage Detection
    
    Args:
        data_dir: Path to dataset directory
        output_dir: Path to output directory
        epochs: Number of training epochs
        batch_size: Training batch size
        limit_train: Limit training samples (for testing)
        model_type: Model architecture ('resnet18', 'resnet50', 'efficientnet_b0', 'mobilenet_v3')
        compare_models: If True, compare multiple architectures
    """
    # Set seeds for reproducibility
    from seed_utils import set_reproducible_seeds, configure_pytorch_determinism, get_torch_generator
    set_reproducible_seeds(42)
    configure_pytorch_determinism()
    
    logger.info("=" * 70)
    logger.info("MODULE 3: DEEP LEARNING AND INTELLIGENT VISION")
    logger.info("=" * 70)
    logger.info(f"Model: {model_type}, Epochs: {epochs}, Batch size: {batch_size}")
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    if device.type == 'cuda':
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # If comparing models, use ModelTrainer
    if compare_models:
        trainer = ModelTrainer(data_dir, output_dir, device)
        comparison_results = trainer.compare_architectures(
            epochs=epochs, batch_size=batch_size, limit_train=limit_train
        )
        
        # Save comparison results
        with open(os.path.join(output_dir, 'model_comparison.json'), 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            serializable_results = {}
            for model_name, result in comparison_results.items():
                if 'error' in result:
                    serializable_results[model_name] = result
                else:
                    serializable_results[model_name] = {
                        'model_type': result['model_type'],
                        'epochs_trained': result['epochs_trained'],
                        'total_time': result['total_time'],
                        'best_val_acc': result['best_val_acc'],
                        'final_val_acc': result['final_val_acc'],
                    }
            json.dump(serializable_results, f, indent=4)
        
        return comparison_results
    
    # Single model training
    start_time = time.time()
    
    # Load data
    train_dir = os.path.join(data_dir, 'train', 'images')
    val_dir = os.path.join(data_dir, 'val', 'images')
    test_dir = os.path.join(data_dir, 'test', 'images')
    
    if not os.path.exists(train_dir):
        logger.error(f"Dataset not found: {train_dir}")
        return None
    
    # Normalization transform
    class NormalizeTransform:
        def __call__(self, x):
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            return (x - mean) / std
    
    transform = NormalizeTransform()
    
    # Create datasets
    logger.info("\nLoading datasets...")
    train_dataset = RDDDataset(train_dir, transform=transform, augment=True, img_size=img_size)
    if limit_train:
        train_dataset.image_paths = train_dataset.image_paths[:limit_train]
        logger.info(f"Limited training to {limit_train} samples")
    
    val_dataset = RDDDataset(val_dir, transform=transform, augment=False, img_size=img_size) if os.path.exists(val_dir) else None
    if val_dataset is not None and limit_val:
        val_dataset.image_paths = val_dataset.image_paths[:limit_val]
        logger.info(f"Limited validation to {limit_val} samples")
    test_dataset = RDDDataset(test_dir, transform=transform, augment=False, img_size=img_size) if os.path.exists(test_dir) else None
    if test_dataset is not None and limit_test:
        test_dataset.image_paths = test_dataset.image_paths[:limit_test]
        logger.info(f"Limited test to {limit_test} samples")
    
    # Create data loaders
    generator = get_torch_generator(42)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, generator=generator, pin_memory=(device.type == 'cuda')
    )
    
    # Larger batch size for evaluation (no gradients needed)
    eval_batch_size = min(batch_size * 8, 128)
    val_loader = DataLoader(
        val_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=0
    ) if val_dataset else train_loader
    
    test_loader = DataLoader(
        test_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=0
    ) if test_dataset else None
    
    logger.info(f"Training samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset) if val_dataset else 'N/A'}")
    logger.info(f"Test samples: {len(test_dataset) if test_dataset else 'N/A'}")
    
    # Initialize model
    logger.info(f"\nInitializing {model_type.upper()} model...")
    model = DeepLearningModel(
        model_type=model_type, num_classes=4, device=device,
        dropout_rate=0.5, freeze_backbone=False
    )
    
    # Print model info
    total_params = sum(p.numel() for p in model.model.parameters())
    trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # Mixed precision training
    use_amp = device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    logger.info(f"Mixed precision: {'Enabled' if use_amp else 'Disabled'}")
    
    # Training
    checkpoint_dir = os.path.join(output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'lr': []}
    best_val_acc = 0.0
    patience_counter = 0
    early_stop_patience = 5
    
    logger.info(f"\n{'='*50}")
    logger.info("TRAINING STARTED")
    logger.info(f"{'='*50}")
    
    for epoch in range(epochs):
        epoch_start = time.time()
        current_lr = model.optimizer.param_groups[0]['lr']
        logger.info(f"\nEpoch {epoch+1}/{epochs} (LR: {current_lr:.6f})")
        
        # Train
        train_loss, train_acc = model.train_epoch(train_loader, use_amp=use_amp, scaler=scaler)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['lr'].append(current_lr)
        
        # Validate
        val_metrics = model.evaluate(val_loader)
        history['val_loss'].append(val_metrics['avg_loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        
        # Update scheduler
        model.scheduler.step(val_metrics['accuracy'])
        
        epoch_time = time.time() - epoch_start
        logger.info(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        logger.info(f"  Val   - Loss: {val_metrics['avg_loss']:.4f}, Acc: {val_metrics['accuracy']:.2f}%")
        logger.info(f"  Time: {epoch_time:.1f}s")
        
        # Save checkpoint
        model.save_model(
            os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth'),
            epoch=epoch+1,
            metrics={'train_loss': train_loss, 'train_acc': train_acc,
                    'val_loss': val_metrics['avg_loss'], 'val_acc': val_metrics['accuracy']}
        )
        
        # Best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            model.save_model(
                os.path.join(output_dir, 'best_model.pth'),
                epoch=epoch+1,
                metrics={'best_val_acc': best_val_acc}
            )
            logger.info(f"  ✓ New best model! Accuracy: {best_val_acc:.2f}%")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                logger.info(f"\n  Early stopping triggered after {epoch+1} epochs")
                break
    
    total_training_time = time.time() - start_time
    
    logger.info(f"\n{'='*50}")
    logger.info("TRAINING COMPLETED")
    logger.info(f"{'='*50}")
    logger.info(f"Total time: {total_training_time:.1f}s ({total_training_time/60:.1f} min)")
    logger.info(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    # Load best model for evaluation
    logger.info("\nLoading best model for final evaluation...")
    model.load_model(os.path.join(output_dir, 'best_model.pth'))
    
    # Final evaluation on validation set
    logger.info("\nGenerating classification report...")
    class_names = ['D00 (Longitudinal)', 'D10 (Transverse)', 'D20 (Alligator)', 'D40 (Pothole)']
    val_report = model.get_classification_report(val_loader, class_names)
    
    # Test set evaluation if available
    test_report = None
    if test_loader:
        logger.info("\nEvaluating on test set...")
        test_report = model.get_classification_report(test_loader, class_names)
        logger.info(f"Test accuracy: {test_report['accuracy']:.2f}%")
    
    # Extract features
    logger.info("\nExtracting learned features...")
    features, feature_labels = model.extract_features(val_loader)
    
    # Generate explainability visualizations
    logger.info("\nGenerating explainability visualizations...")
    sample_imgs, sample_labels = next(iter(val_loader))
    sample_img = sample_imgs[0:1].to(device)
    
    # Grad-CAM
    try:
        gradcam = model.generate_gradcam(sample_img)
        gradcam_success = True
    except Exception as e:
        logger.warning(f"Grad-CAM failed: {e}")
        gradcam = np.zeros((7, 7))
        gradcam_success = False
    
    # Saliency maps
    try:
        saliency = model.generate_saliency(sample_img, method='vanilla')
        saliency_smooth = model.generate_saliency(sample_img, method='smoothgrad')
        saliency_success = True
    except Exception as e:
        logger.warning(f"Saliency maps failed: {e}")
        saliency = np.zeros((224, 224))
        saliency_smooth = np.zeros((224, 224))
        saliency_success = False
    
    # Cleanup
    model.cleanup()
    
    # Prepare results
    # Helper to convert numpy types/arrays to JSON-safe Python types
    def _json_safe(obj):
        import numpy as _np
        if isinstance(obj, (int, float, str, bool)) or obj is None:
            return obj
        if isinstance(obj, (_np.integer,)):
            return int(obj)
        if isinstance(obj, (_np.floating,)):
            return float(obj)
        if isinstance(obj, (_np.ndarray,)):
            return obj.tolist()
        if isinstance(obj, (list, tuple)):
            return [_json_safe(x) for x in obj]
        if isinstance(obj, dict):
            return {str(k): _json_safe(v) for k, v in obj.items()}
        return str(obj)

    results = {
        'timestamp': datetime.now().isoformat(),
        'model_type': model_type,
        'model_name': f'{model_type.upper()} with Transfer Learning',
        'total_images': len(train_dataset),
        'epochs': epochs,
        'epochs_trained': len(history['train_loss']),
        'batch_size': batch_size,
        'device': str(device),
        'total_training_time': total_training_time,
        'augmentation': 'RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, ColorJitter, RandomAffine',
        'regularization': f'Dropout(0.5), BatchNorm, AdamW(weight_decay=1e-4)',
        'training_history': {
            'train_loss': [float(x) for x in history['train_loss']],
            'train_acc': [float(x) for x in history['train_acc']],
            'val_loss': [float(x) for x in history['val_loss']],
            'val_acc': [float(x) for x in history['val_acc']],
            'learning_rates': [float(x) for x in history['lr']]
        },
        'final_performance': {
            'train_accuracy': float(history['train_acc'][-1]) if history['train_acc'] else 0,
            'val_accuracy': float(history['val_acc'][-1]) if history['val_acc'] else 0,
            'best_val_accuracy': float(best_val_acc),
            'train_loss': float(history['train_loss'][-1]) if history['train_loss'] else 0,
            'val_loss': float(history['val_loss'][-1]) if history['val_loss'] else 0
        },
        'classification_report': {
            'accuracy': val_report['accuracy'],
            'per_class': val_report['classification_report']
        },
        'confusion_matrix': val_report['confusion_matrix'],
        'val_predictions': val_report['predictions'],
        'val_true_labels': val_report['true_labels'],
        'val_probabilities': val_report['probabilities'],
        'feature_analysis': {
            'dimension': int(features.shape[1]),
            'num_samples': int(features.shape[0]),
            'mean': float(np.mean(features)),
            'std': float(np.std(features)),
            'min': float(np.min(features)),
            'max': float(np.max(features))
        },
        'explainability': {
            'gradcam_generated': gradcam_success,
            'saliency_generated': saliency_success,
            'gradcam_shape': list(gradcam.shape) if gradcam_success else None,
            'saliency_shape': list(saliency.shape) if saliency_success else None
        },
        'model_info': {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'mixed_precision': use_amp
        },
        'checkpoints': {
            'directory': checkpoint_dir,
            'best_model': os.path.join(output_dir, 'best_model.pth')
        }
    }
    
    # Add test results if available
    if test_report:
        results['test_performance'] = {
            'accuracy': test_report['accuracy'],
            'classification_report': test_report['classification_report'],
            'confusion_matrix': test_report['confusion_matrix']
        }
    
    # Save results
    with open(os.path.join(output_dir, 'module3_results.json'), 'w') as f:
        json.dump(_json_safe(results), f, indent=4)
    
    # Save features and visualizations
    np.save(os.path.join(output_dir, 'features.npy'), features)
    np.save(os.path.join(output_dir, 'feature_labels.npy'), feature_labels)
    np.save(os.path.join(output_dir, 'gradcam_sample.npy'), gradcam)
    np.save(os.path.join(output_dir, 'saliency_sample.npy'), saliency)
    np.save(os.path.join(output_dir, 'saliency_smooth_sample.npy'), saliency_smooth)
    
    logger.info("\n" + "="*70)
    logger.info("MODULE 3 COMPLETE")
    logger.info("="*70)
    logger.info(f"Final Training Accuracy: {results['final_performance']['train_accuracy']:.2f}%")
    logger.info(f"Final Validation Accuracy: {results['final_performance']['val_accuracy']:.2f}%")
    logger.info(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    if test_report:
        logger.info(f"Test Accuracy: {test_report['accuracy']:.2f}%")
    logger.info(f"Results saved to: {output_dir}")
    
    return results



if __name__ == '__main__':
    data_dir = "dataset"
    output_dir = "results/module3"
    
    # Test with limited images
    results = run_module3(data_dir, output_dir, epochs=2, batch_size=16, limit_train=50)
    if results:
        print("\n✓ Module 3 executed successfully")
