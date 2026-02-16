# Brain Tumor Segmentation with 3D Attention U-Net

A deep learning project for automatic segmentation of brain tumors using multi-modal MRI data from the BraTS 2020 dataset. This implementation features a GPU-optimized 3D Attention U-Net architecture that effectively processes volumetric medical imaging data.

## Overview

Brain tumor segmentation is a critical task in medical image analysis that enables accurate diagnosis and treatment planning. This project implements a state-of-the-art 3D convolutional neural network with attention mechanisms to identify and segment brain tumor regions from multi-modal MRI scans.

## Features

- **Multi-Modal MRI Processing**: Integrates T1, T1-Contrast Enhanced (T1ce), T2, and FLAIR MRI modalities
- **3D Attention U-Net Architecture**: Incorporates spatial attention mechanisms for improved feature localization
- **GPU-Optimized**: Implements memory-efficient GPU processing with TensorFlow 2.x
- **BraTS 2020 Dataset**: Trained on the official Brain Tumor Segmentation dataset
- **Custom Loss Functions**: Uses Dice loss and BCE-Dice combined loss for better tumor region detection
- **Batch Normalization & Dropout**: Regularization techniques to prevent overfitting

## Dataset

The project uses the **BraTS 2020 (Brain Tumor Segmentation 2020)** dataset:
- **Training Samples**: 369 patient scans
- **Modalities**: 4 MRI sequences per patient (T1, T1ce, T2, FLAIR)
- **Resolution**: High-resolution 3D volumetric data (typically 240×240×155 voxels)
- **Tumor Classes**: Necrosis, Edema, Enhancing Tumor, Non-enhancing Tumor

Download the dataset: [BraTS 2020 on Kaggle](https://www.kaggle.com/awsaf49/brats20-dataset-training-validation)

## Architecture

### Model Components

1. **Encoder Branches**: Four parallel encoder branches process each MRI modality independently
2. **Feature Fusion**: Multi-modal features are concatenated at the bottleneck
3. **Attention Mechanisms**: Spatial attention gates enhance feature relevance at each decoder level
4. **Decoder Path**: Progressive upsampling with attention-guided skip connections
5. **Output Layer**: Sigmoid activation for binary segmentation

### Key Hyperparameters

| Parameter | Value |
|-----------|-------|
| Input Shape | 64×64×16 voxels per modality |
| Batch Size | 2 |
| Learning Rate | 1e-4 |
| Optimizer | Adam |
| Loss Function | BCE + Dice Loss |
| Epochs | 40 |
| Number of Classes | 1 (binary tumor segmentation) |

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd brain-tumor-segmentation

# Install dependencies
pip install tensorflow
pip install nibabel
pip install scipy
pip install numpy
pip install matplotlib
pip install kaggle
```

## Usage

1. **Download the BraTS 2020 dataset** from Kaggle and extract it
2. **Set the DATA_DIR path** in the notebook to point to your dataset location
3. **Run the notebook cells** sequentially to:
   - Load and preprocess MRI data
   - Build and train the 3D Attention U-Net model
   - Evaluate performance on validation set
   - Generate predictions on test data

```python
# Configure GPU
gpus = tf.config.list_physical_devices('GPU')
tf.config.experimental.set_memory_growth(gpu, True)

# Train the model
model.fit(
    train_generator,
    epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch,
    validation_data=val_generator
)
```

## Performance Metrics

- **Dice Coefficient**: Primary metric for tumor segmentation accuracy
- **Binary Cross-Entropy Loss**: Ensures balanced classification
- **Validation Monitoring**: Real-time tracking of model performance

## Results

The trained model achieves competitive performance on brain tumor segmentation with:
- Effective multi-modal feature integration
- Improved spatial attention for accurate tumor localization
- Robust generalization across different tumor types and patients

## Requirements

- Python 3.7+
- TensorFlow 2.x
- NumPy
- Nibabel (for NIfTI file handling)
- SciPy
- Matplotlib
- Kaggle CLI (for dataset download)

## Future Work

### Brain Tumor Growth Forecasting
Extending the current segmentation model to predict tumor growth trajectories over time:
- Temporal analysis of sequential MRI scans
- Recurrent neural networks (LSTM/GRU) for time-series prediction
- Integration with clinical variables for personalized forecasting

### Physics-Informed Neural Networks (PINNs)
Incorporating domain knowledge of tumor biology:
- **Reaction-Diffusion Equations**: Model tumor cell migration and proliferation
- **Biomechanical Constraints**: Include tissue elasticity and pressure effects
- **Vascularization Models**: Account for blood vessel formation and oxygen gradients
- **Physics-Constrained Loss Functions**: Enforce physical laws during training

### Advanced Deep Learning Architectures

#### Convolutional Neural Networks (CNN)
- **3D ResNet**: Improved gradient flow with residual connections
- **DenseNet3D**: Dense connections for better feature reuse
- **EfficientNet3D**: Optimized CNN with improved parameter efficiency
- **V-Net**: Volumetric processing with 3D convolutions optimized for medical imaging

#### Transformer-Based Models
- **Vision Transformer (ViT) 3D**: Self-attention mechanisms for capturing global spatial relationships
- **Swin Transformer 3D**: Shifted window attention for efficient volumetric processing
- **Hybrid CNN-Transformer**: Combining CNN feature extraction with transformer attention
- **Cross-Modal Attention**: Enhanced fusion of multi-modal MRI data using transformer layers

### Integrated Approach
Combining physics-informed modeling with deep learning:
- Physics-constrained transformer networks
- CNN-based encoder with PDE solvers in decoder
- Multi-task learning with segmentation and growth prediction
- Uncertainty quantification for clinical reliability

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{brainstumorsegmentation2024,
  title={Brain Tumor Segmentation with 3D Attention U-Net},
  author={Your Name},
  year={2024},
  howpublished={\url{https://github.com/your-repo}},
}
```

## References

- Isensee, F., Kickingereder, P., et al. (2021). "Brain Tumor Segmentation and Radiogenomic Classification using Deep Neural Networks" arXiv.
- BraTS Challenge: https://www.med.upenn.edu/cbica/brats/
- Ronneberger, O., Fischer, P., & Brox, T. (2015). "U-Net: Convolutional Networks for Biomedical Image Segmentation"
- Schlemper, J., et al. (2019). "Attention U-Net: Learning Where to Look for the Pancreas"

## Contact

For questions or collaborations, please reach out through GitHub issues or contact information provided in the repository profile.

---

**Last Updated**: February 2026
