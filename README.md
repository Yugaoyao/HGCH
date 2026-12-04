## PyTorch Implementation
# HGCH
# Heterogeneous Graph Convolutional Hashing for Partial Multi-Label Cross-Modal Retrieval

### 1. Introduction

This is the source code of paper "Heterogeneous Graph Convolutional Hashing for Partial Multi-Label Cross-Modal Retrieval" submitted to AAAI 2027.

### 2. Requirements

- torch~=2.0.1+cu118
- pillow~=9.2.0
- torchvision~=0.15.2+cu118
- tqdm~=4.64.1
- numpy~=1.24.4
- ftfy~=6.1.1
- regex~=2023.5.5
- scipy~=1.10.1
- h5py~=3.7.0
- matplotlib~=3.4.3
- ...

### 3. Preparation

#### 3.1 Download pre-trained CLIP

Pretrained CLIP model could be found in the [CLIP/clip](https://github.com/openai/CLIP/blob/main/clip). 
This code is based on the "ViT-B/32". 
You should download "ViT-B/32" and put it in the project as `./clips/ViT-B-32.pt`

#### 3.2 Generate dataset

You should generate the following `*.mat` file for each dataset. The structure of directory `./data` should be:
```
    data
    ├── coco
    │   ├── caption.mat 
    │   ├── index.mat
    │   └── label.mat 
    ├── flickr25k
    │   ├── caption.mat
    │   ├── index.mat
    │   └── label.mat
    └── nuswide
        ├── caption.mat
        ├── index.mat 
        └── label.mat
```

Please preprocess the dataset to the appropriate input format.

More details about the generation, meaning, and format of each mat file can be found in `./dataset/README.md`.

Additionally, we will release download links for our processed clean datasets soon.

### 4. Train & Test

To run the code, you need to change configurations in settings.py.

