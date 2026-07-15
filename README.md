# Next Word Predictor

A simple deep learning project that predicts the next word in a sentence using an LSTM model. The application is built with Streamlit and provides a clean web interface for entering a text prompt and receiving a predicted next word in real time.

## Project Overview

This project demonstrates how a recurrent neural network, specifically an LSTM model, can be used for next-word prediction based on text sequences. The model is trained on a quote-style dataset and stored as a saved Keras model file, which is then loaded by the Streamlit app for inference.

## Features

- Predicts the next word from a user-provided text input
- Uses a trained LSTM neural network
- Provides a simple and interactive Streamlit web interface
- Loads pretrained model assets such as tokenizer and padding configuration

## Project Structure

- app.py - Main Streamlit application
- lstm_model.h5 - Trained LSTM model
- tokenizier.pkl - Tokenizer object used for text preprocessing
- max_len.pkl - Maximum sequence length used for padding
- qoute_dataset.csv - Dataset used for training the model

## Tech Stack

- Python
- Streamlit
- TensorFlow / Keras
- NumPy
- Pickle

## Model Used

- LSTM (Long Short-Term Memory) neural network

## Installation

1. Clone the repository or open the project folder.
2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   ```
3. Activate the virtual environment:
   - Windows:
     ```bash
     venv\Scripts\activate
     ```
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```
4. Install the required dependencies:
   ```bash
   pip install streamlit tensorflow numpy pickle-mixin
   ```

## Run the App

Run the following command in the project directory:

```bash
streamlit run app.py
```

The app will open in your browser and you can start typing a phrase to see the predicted next word.

## Example Usage

Enter a phrase like:

```text
what are you
```

The model will predict the most likely next word based on the sequence.

## Notes

- Ensure that the model files (.h5, .pkl) are present in the project directory before running the app.
- This project is intended as a beginner-friendly deep learning demonstration and can be extended with larger datasets and better preprocessing.

## License

This project is for educational and demonstration purposes.
