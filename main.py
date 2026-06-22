"""
🎵 Music Generation with AI - Main Pipeline
Fixed to match your shorter filenames!
"""

import os
import time

def print_banner():
    print("\n" + "=" * 65)
    print("  🎵  MUSIC GENERATION WITH AI  🎵")
    print("  Using LSTM Deep Learning on MIDI Data")
    print("=" * 65)

def print_menu():
    print("\n📋 MENU:")
    print("   [1] Step 1: Download/Collect MIDI Data")
    print("   [2] Step 2: Preprocess Data")
    print("   [3] Step 3: Build & Train Model")
    print("   [4] Step 4: Generate Music")
    print("   [5] Run ALL Steps (Full Pipeline)")
    print("   [6] Quick Demo (Small Dataset, Fast Training)")
    print("   [0] Exit")
    print()

def run_step1():
    print("\n" + "=" * 60)
    print("   📥 STEP 1: COLLECTING MIDI DATA")
    print("=" * 60)
    from collect_data import download_sample_midi_files, list_midi_files
    download_sample_midi_files()
    list_midi_files()

def run_step2():
    print("\n" + "=" * 60)
    print("   🔧 STEP 2: PREPROCESSING DATA")
    print("=" * 60)
    from preprocess_data import parse_all_midi_files, prepare_sequences, save_preprocessed_data
    
    notes = parse_all_midi_files()
    if len(notes) > 0:
        sequence_length = min(100, len(notes) // 4)
        sequence_length = max(20, sequence_length)
        print(f"\n📏 Using sequence length: {sequence_length}")
        network_input, network_output, n_vocab, note_to_int, int_to_note = prepare_sequences(notes, sequence_length=sequence_length)
        save_preprocessed_data(notes, network_input, network_output, n_vocab, note_to_int, int_to_note)
        return True
    return False

def run_step3(epochs=100):
    print("\n" + "=" * 60)
    print("   🧠 STEP 3: BUILDING & TRAINING MODEL")
    print("=" * 60)
    from build_and_train_model import load_preprocessed_data, build_lstm_model, build_simple_model, train_model, plot_training_history
    
    data = load_preprocessed_data()
    if data is None:
        return False
    
    network_input = data['network_input']
    network_output = data['network_output']
    n_vocab = data['n_vocab']
    
    if len(network_input) < 500:
        model = build_simple_model(network_input, n_vocab)
        batch_size = 32
    else:
        model = build_lstm_model(network_input, n_vocab)
        batch_size = 64
    
    history = train_model(model, network_input, network_output, epochs=epochs, batch_size=batch_size)
    try:
        plot_training_history(history)
    except Exception as e:
        print(f"⚠️  Could not plot history: {e}")
    return True

def run_step4():
    print("\n" + "=" * 60)
    print("   🎼 STEP 4: GENERATING MUSIC")
    print("=" * 60)
    # 👇 Added play_midi_file to imports
    from generate_music import load_model_and_data, generate_notes, notes_to_midi, play_midi_info, play_midi_file
    
    model, data = load_model_and_data()
    if model is None or data is None:
        return False
    
    temperatures = [0.6, 0.8, 1.0]
    generated_files = []
    
    for i, temp in enumerate(temperatures):
        print(f"\n🎵 Generating piece {i+1} (temperature={temp})...")
        generated_notes = generate_notes(model, data, num_notes=200, temperature=temp)
        filename = f"generated_music_temp{temp}.mid"
        output_path = notes_to_midi(generated_notes, output_filename=filename)
        play_midi_info(output_path)
        generated_files.append(output_path)
        
        # 🔊 AUTO-PLAY THE GENERATED MUSIC
        play_midi_file(output_path)
    
    print(f"\n📁 All generated files are in: {os.path.abspath('outputs')}")
    
    # 🎵 Ask if user wants to replay any piece
    print("\n" + "=" * 60)
    print("🎧 REPLAY MENU")
    print("=" * 60)
    while True:
        print("\n🎼 Generated pieces:")
        for idx, f in enumerate(generated_files, 1):
            print(f"   [{idx}] {os.path.basename(f)}")
        print("   [0] Done - Return to main menu")
        
        replay = input("\nEnter number to replay (or 0 to exit): ").strip()
        if replay == '0' or replay == '':
            break
        if replay.isdigit() and 1 <= int(replay) <= len(generated_files):
            play_midi_file(generated_files[int(replay) - 1])
        else:
            print("❌ Invalid choice")
    
    return True

def run_full_pipeline():
    print("\n🚀 Running FULL PIPELINE...\n")
    start_time = time.time()
    run_step1()
    if not run_step2():
        print("❌ Pipeline failed at Step 2"); return
    if not run_step3(epochs=100):
        print("❌ Pipeline failed at Step 3"); return
    run_step4()
    elapsed = time.time() - start_time
    print(f"\n🎉 Full pipeline completed in {elapsed/60:.1f} minutes!")

def run_quick_demo():
    print("\n⚡ Running QUICK DEMO (fewer epochs for fast results)...\n")
    start_time = time.time()
    run_step1()
    if not run_step2():
        print("❌ Demo failed at Step 2"); return
    if not run_step3(epochs=20):
        print("❌ Demo failed at Step 3"); return
    run_step4()
    elapsed = time.time() - start_time
    print(f"\n🎉 Quick demo completed in {elapsed/60:.1f} minutes!")

def main():
    print_banner()
    while True:
        print_menu()
        choice = input("Enter your choice (0-6): ").strip()
        if choice == '1': run_step1()
        elif choice == '2': run_step2()
        elif choice == '3':
            epochs = input("Enter number of epochs (default 100): ").strip()
            epochs = int(epochs) if epochs.isdigit() else 100
            run_step3(epochs=epochs)
        elif choice == '4': run_step4()
        elif choice == '5': run_full_pipeline()
        elif choice == '6': run_quick_demo()
        elif choice == '0':
            print("\n👋 Goodbye! Enjoy your AI-generated music! 🎵"); break
        else:
            print("❌ Invalid choice. Please enter 0-6.")

if __name__ == "__main__":
    main()