# Klasifikasi Penyakit Daun Kentang (TIF701)

Model utama: cnn.keras. Pembanding: mnv2.keras.

## Demo cepat
    pip install -r requirements.txt
    python predict.py path/ke/daun.jpg

## Mengulang eksperimen
    git clone https://github.com/spMohanty/PlantVillage-Dataset ../pv
    curl -L -o mnv2_imagenet.h5 https://github.com/JonathanCMitchell/mobilenet_v2_keras/releases/download/v1.1/mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_128_no_top.h5
    python data.py
    python train.py cnn 12
    python train.py mnv2 10
    python evaluate.py

train.py dan evaluate.py menimpa model, log, dan hasil yang ada. Angka hasil latih ulang bisa sedikit berbeda.
Dataset: PlantVillage (CC BY-SA 3.0). Kode dibuat dengan bantuan AI (Claude).
