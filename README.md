# Efficient Vehicle Plate Recognition

This is the course project for **CSC591/791: Real-time AI**, instructed by **Dr. Xipeng Shen**.

## File Structure

- **CourseProject_LPRNet.pdf**: Detailed project problem statement shared by Dr. Shen.
- **[report.pdf](./latex_report/report.pdf)**: My report with optimizations and answers to the required questions asked in the project.
- **efficient_vehicle_recognition.ipynb**: All-in-one Jupyter notebook for optimizations, data analysis and visualization!
- **latex_report**: Folder containing LaTeX report files
  - **main.tex**: Main LaTeX file for the report
  - **rough.txt**: Rough notes for the report
- **LPRNet_Pytorch**: LPRNet implementation in PyTorch [Git Link](https://github.com/sirius-ai/LPRNet_Pytorch) shared by Dr. Shen in the project problem statement PDF.
  - **ccpd**: Dataset folder
    - **CCPD2019.zip**: Compressed CCPD dataset [Link](https://drive.google.com/file/d/1rdEsCUcIUaYOVRkx5IMTRNA7PcGMmSgc/view)
    - **ccpd_dataset**: [Dataset Link](https://github.com/detectRecog/CCPD)
- **data**: Data preprocessing utilities and images
	- **train**: A collection of images from CCPD, post-processed for entry into LPRNet
	- **validation**: A collection of images from CCPD, post-processed for validation
	- **test**: A collection of images from CCPD, post-processed for testing
  - **model**: Model architecture code
  - **test_LPRNet.py**: Script for testing the model
  - **train_LPRNet.py**: Script for training the model
  - **weights**: Pre-trained weights or checkpoints
- **requirements.txt**: python packages required for this project.

## For the TA/Grader
### 1. Clone the Repository
```bash
git clone https://github.ncsu.edu/schundu3/RTAI
cd RTAI
```

### 2. Download the Dataset
Download `CCPD2019.zip` into the `ccpd` folder as mentioned in the file structure above.

### 3. Set Up the Virtual Environment
Activate the virtual environment to ensure all necessary tools are available:
```bash
python3 -m venv rtai_virtEnv
source rtai_virtEnv/bin/activate
pip install -r requirements.txt
```

### 4. Prepare the Data
Create the required directories and preprocess the data:
```bash
mkdir -p LPRNet_Pytorch/data/train LPRNet_Pytorch/data/validation
cd LPRNet_Pytorch/data
python preprocess.py
cd ..
```

### 5. Train the Model
Run the training script to generate a new `.pth` file under the `weights` directory:
```bash
python train_LPRNet.py
```
Optionally, rename the latest `.pth` file to `LPRNet_courseProject_base.pth`.

### 6. Run the Jupyter Notebook
Execute the `efficient_vehicle_recognition.ipynb` notebook cell by cell, following the sections and comments provided.

## Tools Used

- TVM
- PyTorch

## Metrics
- **Quality**: Used test accuracy as the metric of quality.
- **Speed**: Measured inference speed ARC (cluster at NC State managed by Dr. Frank Mueller) GPUs.
- **Size**: The size of the model (interms of nnzs, and size of ONNX file).

## Report
- Please refer to `report.pdf` for the detailed project report.
- The LaTeX source files for the report can be found in the `latex_report` directory.
