"""
Step 4: Generate New Music and Save as MIDI
Uses the trained model to generate new music sequences.
"""

import os
import pickle
import time
import numpy as np
from datetime import datetime

import tensorflow as tf
import pygame
from music21 import instrument, note, chord, stream, tempo, meter


def play_midi_file(midi_path):
    """Auto-play the generated MIDI file in terminal."""
    print("\n" + "🎧" * 30)
    print(f"▶️  NOW PLAYING: {midi_path}")
    print("🎧" * 30)
    print("   (Press Ctrl+C to skip to next track)\n")

    try:
        pygame.mixer.init()
        pygame.mixer.music.load(midi_path)
        pygame.mixer.music.play()

        # Wait while music plays
        while pygame.mixer.music.get_busy():
            time.sleep(1)

        print("✅ Finished playing!\n")
        pygame.mixer.quit()

    except KeyboardInterrupt:
        pygame.mixer.music.stop()
        pygame.mixer.quit()
        print("\n⏭️  Skipped!\n")
        time.sleep(1)
    except Exception as e:
        print(f"\n❌ Could not play file: {e}")
        print("   Tip: Make sure pygame is installed: pip install pygame\n")


def load_model_and_data():
    """Load the trained model and preprocessed data."""
    # Load preprocessed data
    data_path = os.path.join("preprocessed_data", "preprocessed_data.pkl")
    if not os.path.exists(data_path):
        print("❌ No preprocessed data found! Run step2 first.")
        return None, None
    
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"✅ Loaded preprocessed data (vocab: {data['n_vocab']})")
    
    # Load trained model
    model_path = "saved_models/best_model.keras"
    if not os.path.exists(model_path):
        model_path = "saved_models/final_model.keras"
    
    if not os.path.exists(model_path):
        print("❌ No trained model found! Run step3 first.")
        return None, None
    
    model = tf.keras.models.load_model(model_path)
    print(f"✅ Loaded model from: {model_path}")
    
    return model, data


def generate_notes(model, data, num_notes=200, temperature=1.0):
    """
    Generate new note sequences using the trained model.
    
    Args:
        model: Trained Keras model
        data: Preprocessed data dictionary
        num_notes: Number of notes to generate
        temperature: Controls randomness (0.1=conservative, 2.0=creative)
    
    Returns:
        List of generated note strings
    """
    network_input = data['network_input']
    int_to_note = data['int_to_note']
    n_vocab = data['n_vocab']
    
    print(f"\n🎼 Generating {num_notes} notes (temperature={temperature})...")
    
    # Pick a random starting sequence from the training data
    start_idx = np.random.randint(0, len(network_input) - 1)
    pattern = list(network_input[start_idx].flatten())
    
    generated_notes = []
    
    for i in range(num_notes):
        # Reshape pattern for prediction
        prediction_input = np.reshape(pattern, (1, len(pattern), 1))
        prediction_input = prediction_input / float(n_vocab) if np.max(prediction_input) > 1 else prediction_input
        
        # Get prediction from model
        prediction = model.predict(prediction_input, verbose=0)[0]
        
        # Apply temperature scaling
        prediction = np.log(prediction + 1e-8) / temperature
        prediction = np.exp(prediction) / np.sum(np.exp(prediction))
        
        # Sample from the probability distribution
        index = np.random.choice(len(prediction), p=prediction)
        
        # Convert integer back to note
        result = int_to_note[index]
        generated_notes.append(result)
        
        # Update pattern: remove first element, add new prediction
        pattern.append(index / float(n_vocab))
        pattern = pattern[1:]
        
        # Progress indicator
        if (i + 1) % 50 == 0:
            print(f"   Generated {i + 1}/{num_notes} notes...")
    
    print(f"✅ Generated {len(generated_notes)} notes!")
    return generated_notes


def notes_to_midi(generated_notes, output_filename="generated_music.mid", bpm=120):
    """
    Convert generated note strings back to a MIDI file.
    
    Args:
        generated_notes: List of note strings from the model
        output_filename: Name of the output MIDI file
        bpm: Tempo in beats per minute
    """
    os.makedirs("outputs", exist_ok=True)
    output_path = os.path.join("outputs", output_filename)
    
    print(f"\n🎹 Converting {len(generated_notes)} notes to MIDI...")
    
    offset = 0  # Current position in the piece
    output_notes = []
    
    for pattern in generated_notes:
        try:
            # Pattern is a chord (contains dots like "4.7.11")
            if ('.' in pattern) or pattern.isdigit():
                chord_notes = pattern.split('.')
                notes_in_chord = []
                for current_note in chord_notes:
                    try:
                        new_note = note.Note(int(current_note))
                        new_note.storedInstrument = instrument.Piano()
                        notes_in_chord.append(new_note)
                    except Exception:
                        continue
                
                if notes_in_chord:
                    new_chord = chord.Chord(notes_in_chord)
                    new_chord.offset = offset
                    output_notes.append(new_chord)
            else:
                # Pattern is a single note (like "C4", "D#5")
                new_note = note.Note(pattern)
                new_note.offset = offset
                new_note.storedInstrument = instrument.Piano()
                output_notes.append(new_note)
        except Exception as e:
            # Skip notes that can't be parsed
            pass
        
        # Increment offset (vary rhythm slightly for more musical output)
        offset += np.random.choice([0.25, 0.5, 0.5, 0.5, 0.75, 1.0])
    
    # Create MIDI stream
    midi_stream = stream.Stream()
    
    # Add tempo marking
    midi_stream.append(tempo.MetronomeMark(number=bpm))
    
    # Add time signature
    midi_stream.append(meter.TimeSignature('4/4'))
    
    # Add all notes
    for n in output_notes:
        midi_stream.append(n)
    
    # Write to MIDI file
    midi_stream.write('midi', fp=output_path)
    
    print(f"✅ MIDI file saved to: {output_path}")
    print(f"   Total notes/chords: {len(output_notes)}")
    print(f"   Duration: ~{offset:.1f} beats ({offset/bpm*60:.1f} seconds at {bpm} BPM)")
    
    return output_path


def generate_multiple_pieces(model, data, num_pieces=3, notes_per_piece=200, auto_play=True):
    """Generate multiple music pieces with different temperatures."""
    temperatures = [0.5, 0.8, 1.0, 1.2, 1.5]
    
    generated_files = []
    
    for i in range(min(num_pieces, len(temperatures))):
        temp = temperatures[i]
        print(f"\n{'='*50}")
        print(f"🎵 Generating piece {i+1}/{num_pieces} (temperature={temp})")
        print(f"{'='*50}")
        
        # Generate notes
        generated_notes = generate_notes(
            model, data, 
            num_notes=notes_per_piece, 
            temperature=temp
        )
        
        # Convert to MIDI
        timestamp = datetime.now().strftime("%H%M%S")
        filename = f"generated_piece_{i+1}_temp{temp}_{timestamp}.mid"
        output_path = notes_to_midi(generated_notes, output_filename=filename)
        generated_files.append(output_path)
        
        # Show analysis
        play_midi_info(output_path)
        
        # 🔊 AUTO-PLAY the generated music
        if auto_play:
            play_midi_file(output_path)
    
    return generated_files


def play_midi_info(midi_path):
    """Display information about the generated MIDI file."""
    from music21 import converter
    
    try:
        midi = converter.parse(midi_path)
        print(f"\n📊 Generated Music Analysis:")
        print(f"   File: {midi_path}")
        print(f"   Duration: {midi.duration.quarterLength:.1f} quarter notes")
        
        notes_count = 0
        chords_count = 0
        for element in midi.flat.notes:
            if isinstance(element, note.Note):
                notes_count += 1
            elif isinstance(element, chord.Chord):
                chords_count += 1
        
        print(f"   Notes: {notes_count}")
        print(f"   Chords: {chords_count}")
        print(f"   Total elements: {notes_count + chords_count}")
    except Exception as e:
        print(f"   ⚠️  Could not analyze: {e}")


if __name__ == "__main__":
    print("=" * 60)
    print("   STEP 4: GENERATE NEW MUSIC")
    print("=" * 60)
    
    # Load model and data
    model, data = load_model_and_data()
    
    if model is None or data is None:
        print("❌ Please run steps 1-3 first!")
        exit()
    
    # Generate a single piece
    print("\n" + "=" * 50)
    print("🎵 Generating a single music piece...")
    print("=" * 50)
    
    generated_notes = generate_notes(model, data, num_notes=200, temperature=0.8)
    output_path = notes_to_midi(generated_notes, output_filename="generated_music.mid")
    play_midi_info(output_path)
    
    # 🔊 AUTO-PLAY the first piece
    play_midi_file(output_path)
    
    # Generate multiple pieces with different temperatures
    print("\n" + "=" * 50)
    print("🎵 Generating multiple pieces with varying creativity...")
    print("=" * 50)
    
    generated_files = generate_multiple_pieces(model, data, num_pieces=3, notes_per_piece=150, auto_play=True)
    
    print("\n" + "=" * 60)
    print("🎉 ALL GENERATED FILES:")
    print("=" * 60)
    for f in generated_files:
        print(f"   🎵 {f}")
    
    print(f"\n📁 All files saved in: {os.path.abspath('outputs')}")
    print("\n💡 You can also open .mid files with:")
    print("   - Windows Media Player")
    print("   - VLC Media Player")
    print("   - MuseScore (for sheet music view)")
    print("   - Any DAW (FL Studio, GarageBand, etc.)")