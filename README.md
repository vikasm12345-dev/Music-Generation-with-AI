# 🎵 Music Generation with AI

An AI-powered music generation project that uses **LSTM Neural Networks** to learn from MIDI files and create brand new music!

## 🎯 Features

- 🎼 Collect MIDI music data
- 🔄 Preprocess music using `music21`
- 🧠 Build & train LSTM deep learning model
- 🎶 Generate new MIDI music sequences
- 🔊 Play and save generated audio

## 📁 Project Structure

```
Music-Generation-AI/
├── collect_data.py          # Collect MIDI files
├── preprocess_data.py       # Preprocess into note sequences
├── build_and_train_model.py # Build & train LSTM
├── generate_music.py        # Generate new music
├── play_music.py            # Play generated MIDI
├── test_audio.py            # Test audio output
├── main.py                  # Main pipeline runner
└── README.md
```

## 🛠 Tech Stack

- Python 3.10
- TensorFlow / Keras
- music21
- NumPy
- LSTM Neural Network

## 🚀 Installation

```bash
git clone https://github.com/YOUR-USERNAME/Music-Generation-AI.git
cd Music-Generation-AI

python -m venv venv
venv\Scripts\activate

pip install music21 tensorflow numpy tqdm pygame
```

## 📝 Usage

Run the main pipeline:
```bash
python main.py
```

Or run each step individually:
```bash
python collect_data.py
python preprocess_data.py
python build_and_train_model.py
python generate_music.py
python play_music.py
```

## 👨‍💻 Author

Made as part of AI Internship Task 3 🎓

## 📜 License

MIT License