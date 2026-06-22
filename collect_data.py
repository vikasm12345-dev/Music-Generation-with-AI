"""
Step 1: Collect MIDI Music Data (FIXED - Working Download URLs)
Downloads classical piano MIDI files from reliable GitHub sources.
"""

import os
import urllib.request

def create_midi_folder():
    os.makedirs("midi_files", exist_ok=True)
    print("✅ 'midi_files' folder ready.")

def download_sample_midi_files():
    """Download MIDI files from reliable GitHub sources."""
    
    # These are RELIABLE working URLs from GitHub repositories
    base_url = "https://raw.githubusercontent.com/Skuldur/Classical-Piano-Composer/master/midi_songs/"
    
    midi_files_list = [
        "EyesOnMePiano.mid",
        "ahead_on_our_way_piano.mid",
        "balambmedley.mid",
        "BlueStone_LastDungeon.mid",
        "braska.mid",
        "Cids.mid",
        "cosmo.mid",
        "costadsol.mid",
        "dayafter.mid",
        "DOS.mid",
        "electric_de_chocobo.mid",
        "Eternal_Harvest.mid",
        "FF11_Awakening_piano.mid",
        "FF3_Battle_(Piano).mid",
        "Ff7-Cinco.mid",
        "Ff7-Jenova_Absolute.mid",
        "Ff7-One_Winged.mid",
        "ff4-airship.mid",
        "ff4-fight1.mid",
        "ff4-town.mid",
        "ff4_piano_collections-main_theme.mid",
        "ff6shap.mid",
        "ff7themep.mid",
        "ff8-lfax.mid",
        "FFIII_Edgar_And_Sabin_Piano.mid",
        "FFIXQuMarshPiano.mid",
        "FFIX_Piano.mid",
        "FFVII_BATTLE.mid",
        "Fierce_Battle_(Piano).mid",
        "Finalfantasy5gilgam.mid",
        "Finalfantasy6fanfarecomplete.mid",
        "Fyw_piano.mid",
        "gerudo.mid",
        "Gold_Silver_Rival_Battle.mid",
        "great_war.mid",
        "HighwindTakestotheSkies.mid",
        "JENOVA.mid",
        "Kingdom_Hearts_Dearly_Beloved.mid",
        "Kingdom_Hearts_Traverse_Town.mid",
        "Life_Stream.mid",
        "Oppressed.mid",
        "path_of_repentance.mid",
        "pkelite4.mid",
        "redxiii.mid",
        "relmstheme-piano.mid",
        "roseofmay-piano.mid",
        "rufus.mid",
        "sandy.mid",
        "sera_.mid",
        "sobf.mid",
        "Still_Alive-1.mid",
        "Suteki_Da_Ne_(Piano_Version).mid",
        "thoughts.mid",
        "tifap.mid",
        "tpirtsd.mid",
        "traitor.mid",
        "ultima.mid",
        "ViviinAlexandria.mid",
        "waltz_de_choco.mid",
        "z_aeristhemepiano.mid",
    ]
    
    create_midi_folder()
    
    downloaded = 0
    failed = 0
    
    print(f"\n🎵 Downloading classical-style MIDI files...")
    print(f"📡 Source: GitHub (Classical-Piano-Composer dataset)\n")
    
    for filename in midi_files_list:
        filepath = os.path.join("midi_files", filename)
        
        if os.path.exists(filepath) and os.path.getsize(filepath) > 100:
            print(f"⏭️  Already exists: {filename}")
            downloaded += 1
            continue
        
        url = base_url + filename
        try:
            print(f"⬇️  Downloading: {filename}...")
            urllib.request.urlretrieve(url, filepath)
            size = os.path.getsize(filepath)
            if size > 100:
                print(f"   ✅ Saved ({size/1024:.1f} KB)")
                downloaded += 1
            else:
                os.remove(filepath)
                failed += 1
        except Exception as e:
            print(f"   ❌ Failed: {e}")
            failed += 1
    
    print(f"\n{'='*55}")
    print(f"🎵 Successfully downloaded: {downloaded} MIDI files")
    print(f"❌ Failed: {failed} files")
    print(f"📁 Location: {os.path.abspath('midi_files')}")
    print(f"{'='*55}")
    
    return downloaded

def list_midi_files():
    midi_folder = "midi_files"
    if not os.path.exists(midi_folder):
        print("❌ No midi_files folder found.")
        return []
    
    files = [f for f in os.listdir(midi_folder) if f.endswith(('.mid', '.midi'))]
    print(f"\n📋 Found {len(files)} MIDI files in 'midi_files/' folder")
    return files

if __name__ == "__main__":
    print("=" * 60)
    print("   STEP 1: COLLECT MIDI MUSIC DATA")
    print("=" * 60)
    download_sample_midi_files()
    list_midi_files()