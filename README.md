# MRI Brain Tissue Segmentation

An automated MRI brain tissue segmentation tool using K-means clustering to classify brain regions from MRI scans.

![Segmentation Output](segmentation_output.png)

## What it does

This tool loads a real MRI brain scan and automatically segments it into 3 tissue types:

- 🔵 **Background** — area outside the brain
- 🔴 **Grey Matter** — outer brain tissue (thinking and processing regions)
- 🟡 **White Matter** — inner brain connections between regions

## Technologies Used

- **Python 3.13**
- **NiBabel** — loading MRI files
- **NumPy** — numerical processing
- **Scikit-learn** — K-means clustering
- **Matplotlib** — visualisation
- **Nilearn** — neuroimaging datasets

## Installation

```bash
git clone https://github.com/kuljit-medtech/mri-segmentation.git
cd mri-segmentation
python -m venv venv
venv\Scripts\activate
pip install nibabel nilearn matplotlib numpy scipy scikit-learn
```

## Usage

```bash
python segmentation.py
```

## About

Developed by **Kuljit Singh** — MS student at Otto Von Guericke University, Magdeburg, Germany.

- 🔗 [MRI Brain Viewer](https://github.com/kuljit-medtech/mri-brain-viewer)
- 🔗 [hazen Contribution](https://github.com/GSTT-CSC/hazen/pull/516)