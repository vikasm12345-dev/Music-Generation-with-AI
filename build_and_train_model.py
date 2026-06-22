"""
Step 3: Build and Train a Deep Learning Model (LSTM)
Uses TensorFlow/Keras to build an LSTM network for music generation.
"""

import os
import pickle
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    LSTM, Dense, Dropout, Activation, 
    BatchNormalization, Bidirectional
)
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

def load_preprocessed_data(save_folder="preprocessed_data"):
    """Load preprocessed data."""
    filepath = os.path.join(save_folder, "preprocessed_data.pkl")
    
    if not os.path.exists(filepath):
        print("❌ No preprocessed data found! Run step2 first.")
        return None
    
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    print(f"✅ Loaded preprocessed data")
    print(f"   Input shape: {data['network_input'].shape}")
    print(f"   Output shape: {data['network_output'].shape}")
    print(f"   Vocabulary size: {data['n_vocab']}")
    
    return data

def build_lstm_model(network_input, n_vocab):
    """
    Build the LSTM neural network model.
    
    Architecture:
    - Bidirectional LSTM layers to capture patterns in both directions
    - Dropout layers to prevent overfitting
    - BatchNormalization for stable training
    - Dense output layer with softmax activation
    """
    print("\n🏗️  Building LSTM Model...")
    
    model = Sequential()
    
    # First LSTM Layer
    model.add(LSTM(
        256,
        input_shape=(network_input.shape[1], network_input.shape[2]),
        return_sequences=True,
        recurrent_dropout=0.1
    ))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    # Second LSTM Layer
    model.add(LSTM(256, return_sequences=True, recurrent_dropout=0.1))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    # Third LSTM Layer
    model.add(LSTM(256, recurrent_dropout=0.1))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    # Dense Layers
    model.add(Dense(256, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    model.add(Dense(128, activation='relu'))
    model.add(BatchNormalization())
    model.add(Dropout(0.3))
    
    # Output Layer
    model.add(Dense(n_vocab, activation='softmax'))
    
    # Compile the model
    optimizer = Adam(learning_rate=0.001)
    model.compile(
        loss='categorical_crossentropy',
        optimizer=optimizer,
        metrics=['accuracy']
    )
    
    # Print model summary
    model.summary()
    
    print(f"\n✅ Model built successfully!")
    print(f"   Total parameters: {model.count_params():,}")
    
    return model

def build_simple_model(network_input, n_vocab):
    """
    Build a simpler model for smaller datasets or faster training.
    """
    print("\n🏗️  Building Simple LSTM Model...")
    
    model = Sequential()
    
    model.add(LSTM(
        128,
        input_shape=(network_input.shape[1], network_input.shape[2]),
        return_sequences=True
    ))
    model.add(Dropout(0.2))
    
    model.add(LSTM(128))
    model.add(Dropout(0.2))
    
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    
    model.add(Dense(n_vocab, activation='softmax'))
    
    model.compile(
        loss='categorical_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )
    
    model.summary()
    return model

def train_model(model, network_input, network_output, epochs=100, batch_size=64):
    """
    Train the LSTM model.
    
    Args:
        model: Keras model
        network_input: Training input data
        network_output: Training output data
        epochs: Number of training epochs
        batch_size: Batch size for training
    """
    print(f"\n🚀 Starting Training...")
    print(f"   Epochs: {epochs}")
    print(f"   Batch size: {batch_size}")
    print(f"   Training samples: {len(network_input)}")
    
    # Create model save directory
    os.makedirs("saved_models", exist_ok=True)
    
    # Callbacks
    callbacks = [
        # Save best model
        ModelCheckpoint(
            filepath="saved_models/best_model.keras",
            monitor='loss',
            save_best_only=True,
            verbose=1
        ),
        # Early stopping
        EarlyStopping(
            monitor='loss',
            patience=15,
            verbose=1,
            restore_best_weights=True
        ),
        # Reduce learning rate when stuck
        ReduceLROnPlateau(
            monitor='loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        )
    ]
    
    # Train the model
    history = model.fit(
        network_input,
        network_output,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        validation_split=0.1,
        verbose=1
    )
    
    # Save the final model
    model.save("saved_models/final_model.keras")
    print(f"\n💾 Final model saved to: saved_models/final_model.keras")
    
    return history

def plot_training_history(history):
    """Plot training loss and accuracy curves."""
    os.makedirs("outputs", exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot Loss
    axes[0].plot(history.history['loss'], label='Training Loss', color='blue')
    if 'val_loss' in history.history:
        axes[0].plot(history.history['val_loss'], label='Validation Loss', color='red')
    axes[0].set_title('Model Loss During Training', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Plot Accuracy
    axes[1].plot(history.history['accuracy'], label='Training Accuracy', color='green')
    if 'val_accuracy' in history.history:
        axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
    axes[1].set_title('Model Accuracy During Training', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig("outputs/training_history.png", dpi=150, bbox_inches='tight')
    plt.show()
    print("📊 Training history plot saved to: outputs/training_history.png")

if __name__ == "__main__":
    print("=" * 60)
    print("   STEP 3: BUILD AND TRAIN LSTM MODEL")
    print("=" * 60)
    
    # Load preprocessed data
    data = load_preprocessed_data()
    
    if data is None:
        print("❌ Please run step2 first!")
        exit()
    
    network_input = data['network_input']
    network_output = data['network_output']
    n_vocab = data['n_vocab']
    
    # Choose model based on dataset size
    if len(network_input) < 500:
        print("\n⚠️  Small dataset detected. Using simple model.")
        model = build_simple_model(network_input, n_vocab)
        epochs = 50
        batch_size = 32
    else:
        model = build_lstm_model(network_input, n_vocab)
        epochs = 100
        batch_size = 64
    
    # Train the model
    history = train_model(
        model, 
        network_input, 
        network_output, 
        epochs=epochs, 
        batch_size=batch_size
    )
    
    # Plot training history
    plot_training_history(history)
    
    print("\n✅ Training complete!")