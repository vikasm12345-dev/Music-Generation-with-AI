import pygame
import os
import time

def play_midi(midi_file):
    """Play a MIDI file using pygame"""
    print(f"\n🎵 Now playing: {midi_file}")
    print("Press Ctrl+C to stop\n")
    
    pygame.mixer.init()
    pygame.mixer.music.load(midi_file)
    pygame.mixer.music.play()
    
    try:
        while pygame.mixer.music.get_busy():
            time.sleep(1)
    except KeyboardInterrupt:
        pygame.mixer.music.stop()
        print("\n⏹️  Stopped")

if __name__ == "__main__":
    # List all generated MIDI files
    output_folder = "outputs"
    midi_files = [f for f in os.listdir(output_folder) if f.endswith('.mid')]
    
    if not midi_files:
        print("❌ No MIDI files found in outputs/ folder!")
    else:
        print("🎼 Available MIDI files:")
        for i, file in enumerate(midi_files):
            print(f"  [{i+1}] {file}")
        
        choice = int(input("\nEnter file number to play: ")) - 1
        selected = os.path.join(output_folder, midi_files[choice])
        play_midi(selected)