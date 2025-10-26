# src/data_setup.py
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
import xml.etree.ElementTree as ET
import json # New import for COCO
import logging
from sklearn.model_selection import train_test_split
import torchvision.transforms.v2 as T

# --- UPDATED: Universal Object Detection Dataset ---
class ObjectDetectionDataset(Dataset):
    # CHANGE 1: Removed 'image_files' from the required arguments here
    def __init__(self, image_dir, class_map, transforms=None, **kwargs):
        self.image_dir = Path(image_dir)
        self.class_map = class_map
        self.transforms = transforms
        
        self.annot_format = kwargs.get('annot_format')
        
        # Load annotations based on format
        if self.annot_format == 'coco':
            # CHANGE 2: The _load_coco_annotations now also returns the image info from the JSON
            self.coco_annotations, coco_images_info = self._load_coco_annotations(kwargs.get('coco_annot_file'))
            # We now define self.image_files from the data in the JSON file itself
            self.image_files = [img['file_name'] for img in coco_images_info]
            self.image_filename_to_id = {img['file_name']: img['id'] for img in coco_images_info}

        elif self.annot_format == 'voc' or self.annot_format == 'yolo':
            self.annot_dir = Path(kwargs.get('annot_dir'))
            # For these formats, we still need to get the image files by scanning the directory
            self.image_files = sorted([p.name for p in self.image_dir.glob('*.jpg')]) # or .png, etc.
        else:
            raise ValueError(f"Unsupported annotation format: {self.annot_format}")

    def __len__(self):
        return len(self.image_files)

    def _load_coco_annotations(self, annot_file):
        with open(annot_file, 'r') as f:
            coco_data = json.load(f)
        
        # Create a mapping from image_id to annotations for quick lookup
        annotations = {}
        for ann in coco_data['annotations']:
            image_id = ann['image_id']
            if image_id not in annotations:
                annotations[image_id] = []
            annotations[image_id].append(ann)
            
        # Return both the annotations and the image info list
        return annotations, coco_data['images']

    def _parse_voc_annotation(self, annot_path):
        """Parses a Pascal VOC .xml file."""
        boxes, labels = [], []
        if annot_path.exists():
            tree = ET.parse(annot_path)
            root = tree.getroot()
            for member in root.findall('object'):
                class_name = member.find('name').text
                if class_name not in self.class_map: continue
                xmin = int(member.find('bndbox').find('xmin').text)
                ymin = int(member.find('bndbox').find('ymin').text)
                xmax = int(member.find('bndbox').find('xmax').text)
                ymax = int(member.find('bndbox').find('ymax').text)
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(self.class_map[class_name])
        return boxes, labels

    def _parse_yolo_annotation(self, annot_path, img_width, img_height):
        """Parses a YOLO .txt file and denormalizes coordinates."""
        boxes, labels = [], []
        if annot_path.exists():
            with open(annot_path, 'r') as f:
                for line in f.readlines():
                    parts = line.strip().split()
                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:])
                    
                    x_center_abs = x_center * img_width
                    y_center_abs = y_center * img_height
                    box_width = width * img_width
                    box_height = height * img_height

                    xmin = x_center_abs - (box_width / 2)
                    ymin = y_center_abs - (box_height / 2)
                    xmax = x_center_abs + (box_width / 2)
                    ymax = y_center_abs + (box_height / 2)
                    
                    boxes.append([xmin, ymin, xmax, ymax])
                    
                    class_name = list(self.class_map.keys())[list(self.class_map.values()).index(class_id + 1)]
                    labels.append(self.class_map[class_name])
        return boxes, labels
        
    def _parse_coco_annotation(self, image_filename):
        """Looks up annotations for an image in the pre-loaded COCO data."""
        boxes, labels = [], []
        image_id = self.image_filename_to_id.get(image_filename)
        if image_id and image_id in self.coco_annotations:
            for ann in self.coco_annotations[image_id]:
                # COCO category_id might not align with our map if it doesn't start from 1
                # This safer lookup finds the class name by its ID in the JSON categories
                category_id = ann['category_id']
                
                # A robust way to find the class name in your map
                class_name_found = None
                for name, idx in self.class_map.items():
                    # This logic assumes your config's class_names order matches the category IDs in the JSON
                    # This part can be tricky. For now, we assume the IDs match the order after __background__
                    if idx == category_id: # A simple mapping for now
                         class_name_found = name
                         break
                
                if class_name_found:
                    xmin, ymin, width, height = ann['bbox']
                    xmax = xmin + width
                    ymax = ymin + height
                    boxes.append([xmin, ymin, xmax, ymax])
                    labels.append(self.class_map[class_name_found])
        return boxes, labels

    def __getitem__(self, idx):
        image_name = self.image_files[idx]
        image_path = self.image_dir / image_name
        image = Image.open(image_path).convert("RGB")
        img_width, img_height = image.size

        if self.annot_format == 'voc':
            annot_path = self.annot_dir / Path(image_name).with_suffix('.xml')
            boxes, labels = self._parse_voc_annotation(annot_path)
        elif self.annot_format == 'yolo':
            annot_path = self.annot_dir / Path(image_name).with_suffix('.txt')
            boxes, labels = self._parse_yolo_annotation(annot_path, img_width, img_height)
        elif self.annot_format == 'coco':
            boxes, labels = self._parse_coco_annotation(image_name)

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        target = {"boxes": boxes, "labels": labels}
        
        if self.transforms:
            image, target = self.transforms(image, target)
            
        return image, target

# --- The rest of the file (collate_fn, get_transforms, prepare_data) is updated to pass the config ---

def collate_fn(batch):
    return tuple(zip(*batch))

def get_transforms(is_train, cfg):
    """Gets the correct set of transforms for training or validation."""
    image_size = cfg['data_params']['image_size']
    transforms = []
    
    transforms.append(T.Resize((image_size, image_size)))
    if is_train:
        transforms.append(T.RandomHorizontalFlip(0.5))
    
    # --- FIX IS HERE ---
    # 1. Convert the PIL Image to a TorchVision Tensor Image
    transforms.append(T.ToImage()) 
    
    # 2. Convert to float and scale values to [0.0, 1.0]
    transforms.append(T.ToDtype(torch.float32, scale=True))
    
    # 3. Now we can safely normalize the tensor
    transforms.append(T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
    
    return T.Compose(transforms)

# In src/data_setup.py, replace the prepare_data function with this:

def prepare_data(cfg, device):
    """
    Handles data loading for pre-split datasets (train, val, test)
    and creating PyTorch DataLoaders for Object Detection.
    """
    # --- 1. Define paths based on config ---
    base_dir = Path(cfg['data']['base_dir']) # e.g., 'data_od/'
    train_image_dir = base_dir / 'train'
    val_image_dir = base_dir / 'val'
    # test_image_dir = base_dir / 'test' # You can add this if you need a test_loader

    train_annot_file = base_dir / cfg['data']['train_annot_file']
    val_annot_file = base_dir / cfg['data']['val_annot_file']
    # test_annot_file = base_dir / cfg['data']['test_annot_file']

    class_names = cfg['data']['class_names']
    
    class_map = {name: i for i, name in enumerate(class_names)}
    logging.info(f"Class map created: {class_map}")

    # --- 2. Create Datasets for each split ---
    # No need to get image files manually, the COCO parser in the Dataset class does it
    
    # Training dataset
    train_dataset = ObjectDetectionDataset(
        image_dir=train_image_dir,
        class_map=class_map,
        transforms=get_transforms(is_train=True, cfg=cfg),
        annot_format='coco',
        coco_annot_file=train_annot_file
    )
    
    # Validation dataset
    val_dataset = ObjectDetectionDataset(
        image_dir=val_image_dir,
        class_map=class_map,
        transforms=get_transforms(is_train=False, cfg=cfg),
        annot_format='coco',
        coco_annot_file=val_annot_file
    )

    logging.info(f"Loaded {len(train_dataset)} training images and {len(val_dataset)} validation images.")

    # --- 3. Create DataLoaders ---
    batch_size = cfg['data_params']['batch_size']
    num_workers = cfg['data_params']['num_workers']

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn
    )
    # The 'test_loader' in our training script is actually for validation
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn
    )

    # In our code, we pass the validation loader as the "test_loader" to the train function
    return train_dataloader, val_dataloader, class_names 