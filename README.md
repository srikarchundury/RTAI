# Efficient Vehicle Plate Recognition

This is the course project for CSC591/791: Real-time AI, instructed by Dr. Xipeng Shen.

## Project Overview

In this project, you are expected to optimize an existing DNN model, LPRNet, to efficiently recognize vehicle plates. Your optimization should aim to reduce the model size and improve its running speed while maintaining high accuracy.

## Resources

You can find the LPRNet model and its training and testing scripts [here](#).

## Allowed Tools

You may use any optimizations and tools. Some example tools include:
- TVM
- LiteRT (for Android devices)
- XGen
- TensorFlow
- PyTorch
- MNN
- NNI
- TensorRT

## Metrics

### Quality
- Use test accuracy as the metric of quality.

### Speed
- Measure inference speed on either:
	- Google Colab
	- A cellphone (using tools like XGEN, MNN, NNAPI)

### Size
- The size of the model refers to the size of the ONNX file of the DNN model.

## Submission Requirements

### Report
- Describe the original DNN model used.
- Detail the optimizations applied to improve accuracy, speed, and space efficiency.
- Compare the performance (accuracy, speed, size) of the original and optimized models.
- Share lessons learned through the project.
- Provide a link to your GitHub repository containing all scripts and a README with repository structure and testing instructions.
- Submit the report in PDF format.

### Rubric
- Overall clarity and completeness of the report: 30 points
- Experiments: 40 points
	- Include trials of at least two model optimizations to reduce model size.
	- Include at least two MLC optimizations to improve model speed.
	- Provide detailed descriptions of the effects of each optimization.

## Instructions for Graders

- Follow the README in the GitHub repository to test the DNN model and measure inference speed.

