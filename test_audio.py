import pygame
import time
import os

print("🔍 Testing pygame audio...")

# Check pygame version
print(f"pygame version: {pygame.version.ver}")

# Find a MIDI file to test
output_folder = "outputs"
if not os.path.exists(output_folder):
    print(f"❌ Folder '{output_folder}' not found!")
    exit()

midi_files = [f for f in os.listdir(output_folder) if f.endswith('.mid')]
if not midi_files:
    print("❌ No MIDI files in outputs/ folder!")
    exit()

test_file = os.path.join(output_folder, midi_files[0])
print(f"🎵 Testing with: {test_file}")

try:
    pygame.mixer.init()
    print("✅ pygame mixer initialized")
    print(f"   Frequency: {pygame.mixer.get_init()}")
    
    pygame.mixer.music.load(test_file)
    print("✅ MIDI file loaded")
    
    pygame.mixer.music.set_volume(1.0)
    pygame.mixer.music.play()
    print("▶️  Playing... you should hear music NOW!")
    print("   (Waiting 15 seconds...)")
    
    time.sleep(15)
    
    pygame.mixer.music.stop()
    pygame.mixer.quit()
    print("✅ Test complete!")
    
except Exception as e:
    print(f"❌ ERROR: {e}")