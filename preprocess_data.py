"""
Step 2: Preprocess MIDI Data into Note Sequences
Uses music21 to parse MIDI files and extract notes/chords.
"""

import os
import pickle
import numpy as np
from music21 import converter, instrument, note, chord, stream

def parse_midi_file(filepath):
    """
    Parse a single MIDI file and extract notes and chords.
    Returns a list of string representations of notes/chords.
    """
    notes = []
    
    try:
        midi = converter.parse(filepath)
        print(f"   🔍 Parsing: {os.path.basename(filepath)}")
        
        # Try to get just instrument parts
        try:
            parts = instrument.partitionByInstrument(midi)
            if parts:
                notes_to_parse = parts.parts[0].recurse()
            else:
                notes_to_parse = midi.flat.notes
        except Exception:
            notes_to_parse = midi.flat.notes
        
        for element in notes_to_parse:
            if isinstance(element, note.Note):
                # Single note: store pitch as string (e.g., "C4", "D#5")
                notes.append(str(element.pitch))
            elif isinstance(element, chord.Chord):
                # Chord: store as dot-separated string of note integers
                # e.g., "4.7.11" for C-E-G
                notes.append('.'.join(str(n) for n in element.normalOrder))
        
        print(f"   ✅ Extracted {len(notes)} notes/chords")
        
    except Exception as e:
        print(f"   ❌ Error parsing {filepath}: {e}")
    
    return notes

def parse_all_midi_files(midi_folder="midi_files"):
    """
    Parse all MIDI files in the folder.
    Returns a combined list of all notes from all files.
    """
    all_notes = []
    
    if not os.path.exists(midi_folder):
        print("❌ midi_files folder not found! Run step1 first.")
        return []
    
    midi_files = [f for f in os.listdir(midi_folder) if f.endswith(('.mid', '.midi'))]
    
    if not midi_files:
        print("❌ No MIDI files found! Run step1 first.")
        return []
    
    print(f"\n🎵 Parsing {len(midi_files)} MIDI files...\n")
    
    for filename in midi_files:
        filepath = os.path.join(midi_folder, filename)
        notes = parse_midi_file(filepath)
        all_notes.extend(notes)
    
    print(f"\n📊 Total notes/chords extracted: {len(all_notes)}")
    
    # Get unique notes
    unique_notes = sorted(set(all_notes))
    print(f"📊 Unique notes/chords: {len(unique_notes)}")
    
    return all_notes

def prepare_sequences(notes, sequence_length=100):
    """
    Prepare input-output sequences for training the LSTM model.
    
    Args:
        notes: List of note strings
        sequence_length: Number of notes in each input sequence
    
    Returns:
        network_input: numpy array of shape (num_sequences, sequence_length, 1)
        network_output: numpy array of one-hot encoded outputs
        n_vocab: number of unique notes
        note_to_int: mapping dictionary
        int_to_note: reverse mapping dictionary
    """
    # Get all unique notes and create mappings
    unique_notes = sorted(set(notes))
    n_vocab = len(unique_notes)
    
    print(f"\n🔧 Preparing sequences...")
    print(f"   Vocabulary size: {n_vocab}")
    print(f"   Sequence length: {sequence_length}")
    
    # Create note-to-integer mapping
    note_to_int = {note_str: number for number, note_str in enumerate(unique_notes)}
    int_to_note = {number: note_str for number, note_str in enumerate(unique_notes)}
    
    # Create input sequences and corresponding outputs
    network_input = []
    network_output = []
    
    for i in range(0, len(notes) - sequence_length):
        # Input: sequence of notes
        sequence_in = notes[i:i + sequence_length]
        # Output: next note after the sequence
        sequence_out = notes[i + sequence_length]
        
        network_input.append([note_to_int[char] for char in sequence_in])
        network_output.append(note_to_int[sequence_out])
    
    n_patterns = len(network_input)
    print(f"   Total training patterns: {n_patterns}")
    
    # Reshape input for LSTM: (num_sequences, sequence_length, 1)
    network_input = np.reshape(network_input, (n_patterns, sequence_length, 1))
    # Normalize input
    network_input = network_input / float(n_vocab)
    
    # One-hot encode the output
    network_output = np.eye(n_vocab)[network_output]
    
    print(f"   Input shape: {network_input.shape}")
    print(f"   Output shape: {network_output.shape}")
    
    return network_input, network_output, n_vocab, note_to_int, int_to_note

def save_preprocessed_data(notes, network_input, network_output, 
                            n_vocab, note_to_int, int_to_note,
                            save_folder="preprocessed_data"):
    """Save all preprocessed data for later use."""
    os.makedirs(save_folder, exist_ok=True)
    
    data = {
        'notes': notes,
        'network_input': network_input,
        'network_output': network_output,
        'n_vocab': n_vocab,
        'note_to_int': note_to_int,
        'int_to_note': int_to_note
    }
    
    filepath = os.path.join(save_folder, "preprocessed_data.pkl")
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    
    print(f"\n💾 Preprocessed data saved to: {filepath}")
    return filepath

def load_preprocessed_data(save_folder="preprocessed_data"):
    """Load preprocessed data."""
    filepath = os.path.join(save_folder, "preprocessed_data.pkl")
    
    if not os.path.exists(filepath):
        print("❌ No preprocessed data found! Run preprocessing first.")
        return None
    
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    print(f"✅ Loaded preprocessed data from: {filepath}")
    print(f"   Notes: {len(data['notes'])}")
    print(f"   Vocabulary: {data['n_vocab']}")
    print(f"   Training patterns: {data['network_input'].shape[0]}")
    
    return data

if __name__ == "__main__":
    print("=" * 60)
    print("   STEP 2: PREPROCESS MIDI DATA")
    print("=" * 60)
    
    # Parse all MIDI files
    notes = parse_all_midi_files()
    
    if len(notes) > 0:
        # Adjust sequence length based on available data
        sequence_length = min(100, len(notes) // 4)
        sequence_length = max(20, sequence_length)  # Minimum 20
        
        print(f"\n📏 Using sequence length: {sequence_length}")
        
        # Prepare training sequences
        network_input, network_output, n_vocab, note_to_int, int_to_note = \
            prepare_sequences(notes, sequence_length=sequence_length)
        
        # Save preprocessed data
        save_preprocessed_data(
            notes, network_input, network_output,
            n_vocab, note_to_int, int_to_note
        )
        
        # Show some sample notes
        print(f"\n📋 Sample notes (first 20):")
        for i, n in enumerate(notes[:20]):
            print(f"   {i+1:3d}. {n}")
    else:
        print("❌ No notes extracted. Check your MIDI files.")