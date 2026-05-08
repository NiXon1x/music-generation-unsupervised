import os
import torch

#paths for data and folders
PROJECT_ROOT   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR       = os.path.join(PROJECT_ROOT, "data")
RAW_MIDI_DIR   = os.path.join(DATA_DIR, "raw_midi")
PROCESSED_DIR  = os.path.join(DATA_DIR, "processed")
SPLIT_DIR      = os.path.join(DATA_DIR, "train_test_split")
CKPT_DIR       = os.path.join(PROJECT_ROOT, "checkpoints")
OUTPUT_DIR     = os.path.join(PROJECT_ROOT, "outputs")
MIDI_OUT_DIR   = os.path.join(OUTPUT_DIR, "generated_midis")
PLOT_DIR       = os.path.join(OUTPUT_DIR, "plots")
SURVEY_DIR     = os.path.join(OUTPUT_DIR, "survey_results")

#maestro dataset download info
MAESTRO_URL = (
    "https://storage.googleapis.com/magentadata/datasets/maestro/v3.0.0/"
    "maestro-v3.0.0-midi.zip"
)
MAESTRO_JSON = "maestro-v3.0.0.json"

#mapping for music genres
GENRE_NAMES = {0: "Baroque", 1: "Classical", 2: "Romantic", 3: "Modern"}
GENRE_MAP   = {"Baroque": 0, "Classical": 1, "Romantic": 2, "Modern": 3}
N_GENRES    = 4

BAROQUE_KW   = ["bach", "handel", "vivaldi", "rameau", "telemann", "couperin"]
CLASSICAL_KW = ["mozart", "haydn", "clementi", "dussek"]
ROMANTIC_KW  = ["chopin", "liszt", "schubert", "schumann", "brahms",
                "mendelssohn", "grieg", "tchaikovsky", "saint-saëns"]
MODERN_KW    = ["prokofiev", "bartók", "bartok", "ravel", "debussy",
               "scriabin", "rachmaninoff", "satie", "albeniz"]

#settings for piano roll processing
PIANO_ROLL_FS  = 16
SEQ_LEN        = 128
STRIDE         = 64
N_PITCHES      = 88
TEMPO_DEFAULT  = 120.0

#transformer specific settings
MAX_TOKEN_LEN  = 512
VOCAB_SIZE     = None

#hidden dimensions and layers for models
HIDDEN_DIM   = 256
LATENT_DIM   = 64
NUM_LAYERS   = 2
DROPOUT      = 0.20

#detailed transformer config
D_MODEL      = 512
N_HEADS      = 8
N_LAYERS     = 6
D_FF         = 2048

#learning rate and epoch settings
BATCH_SIZE   = 64
LR           = 1e-3
EPOCHS_AE    = 50
EPOCHS_VAE   = 60
EPOCHS_TR    = 40
BETA_START   = 0.0
BETA_END     = 1.0
BETA_WARMUP  = 30
GRAD_ACCUM   = 1
CLIP_GRAD    = 1.0

#gpu and cpu settings
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 2
PIN_MEMORY  = True
