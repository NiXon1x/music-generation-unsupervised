# MAESTRO Neural Music Generation

This project focuses on unsupervised music generation using the MAESTRO dataset. We implemented several models ranging from simple baselines to advanced deep learning architectures like Transformers and Autoencoders. The goal was to see how well these models could learn the structure of classical piano music without any labels.

## Repository Structure

### Notebooks
*   **01_preprocessing.ipynb**: this handles the initial data setup. it converts midi files into tokens for the transformer and piano rolls for the autoencoders.
*   **02_baselines.ipynb**: here we created simple random and markov chain models to use as a baseline for comparison.
*   **03_ae_vae.ipynb**: this contains the implementation of the lstm autoencoder and the variational autoencoder.
*   **04_transformer.ipynb**: this is where we trained our gpt-style transformer on the massive token dataset.
*   **05_evaluation.ipynb**: the final stage where we calculate metrics like diversity and pitch similarity and generate comparison charts.

### Source Code (src/)
*   **src/config.py**: global settings like paths and hyperparameters.
*   **src/preprocessing/**: scripts for parsing midis and tokenizing data.
*   **src/models/**: the actual pytorch architectures for the ae, vae, and transformer.
*   **src/training/**: logic for the training loops and loss calculation.
*   **src/generation/**: functions to turn model outputs back into midi files.
*   **src/evaluation/**: code to calculate how good the generated music sounds.

### Other Folders
*   **checkpoints/**: saved weights for each trained model.
*   **outputs/**: the generated results.
*   **generated_midis/**: contains the final music files. look for `ae_sample_sample_01.mid` for the best results and `task3_transformer_sample_01.mid` for the transformer output.
*   **plots/**: contains the training loss and evaluation charts.
*   **data/**: the raw dataset and processed splits.

## How to Run
1.  mount your google drive in the notebooks.
2.  run the notebooks in order from 01 to 05.
3.  the generated music will appear in the outputs folder.

## Links
*   **MIDI Files (Google Drive)**: [Click here to listen to samples](https://drive.google.com/drive/folders/105bwAOP2rFFVd0Raac5G79pzbTbcmzrJ?usp=sharing)

## Contributions
*   **Safayetul Islam**: worked on the baseline models and the Task 1 LSTM autoencoder architecture.
*   **Md. Mehadi Hasan**: handled the data preprocessing, VAE, transformer architectures, and the final report.

