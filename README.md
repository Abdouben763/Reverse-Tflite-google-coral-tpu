# reverse-tflite-model

Reverse engineering de la Google Coral Edge TPU (chip Beagle / architecture DarwiNN) via capture USB MitM.

## Objectif

Ce projet explore ce qu'il est possible de reconstruire d'un modèle de deep learning à partir du trafic USB intercepté entre un hôte et une Coral Edge TPU, sans accès au fichier `.tflite` compilé.

## Contexte

Lorsqu'un modèle est chargé sur la Coral Edge TPU, le runtime (`libedgetpu`) effectue un prétraitement côté hôte :

1. Il lit le fichier `_edgetpu.tflite` compilé
2. Il extrait le format propriétaire **DWN1** (FlatBuffer) depuis le champ `custom_options`
3. Il sépare le DWN1 en deux exécutables :
   - `Executable[0]` **(EXECUTION_ONLY)** : instructions d'exécution du modèle
   - `Executable[1]` **(PARAMETER_CACHING)** : poids quantifiés du modèle
4. Il envoie ces données sur le bus USB vers le chip Beagle

La capture MitM intercepte ces transferts USB. Le header DWN1 et les métadonnées restent côté hôte et ne transitent pas sur le bus.

## Résultats

- Les **opcodes des instructions** transitent sans modification entre le `.tflite` et le bus USB (100% identiques)
- La **capture USB seule** suffit pour analyser les séquences d'opcodes
- Le nombre de transferts de poids (`0x80→0xFF`) est proportionnel au nombre de couches avec poids
- La présence d'instructions `0x11` (BRANCH) indique une architecture avec boucles (MobileNet, Inception vs EfficientNet)
- Le champ `vs_reg` des instructions `0x40` correspond au tile TPU actif (progression 0→N)

## Structure du projet

```
reverse-tflite-model/
│
├── app/                        # Scripts d'analyse principaux
│   ├── analyse_tflite.py       # Extrait les instructions depuis un _edgetpu.tflite
│   ├── analyse_instructions.py # Analyse la distribution des opcodes
│   ├── analyse_wireshark.py    # Extrait les instructions depuis une capture Wireshark
│   ├── compare_instructions.py # Compare les instructions tflite vs Wireshark
│   ├── decode_instructions.py  # Décode les instructions en champs bitfield (ISA Beagle)
│   ├── analyse_bin.py          # Statistiques sur les poids bruts (.bin)
│   ├── platforms/darwinn/      # Parsers FlatBuffer pour le format DWN1
│   └── tflite/                 # Parsers FlatBuffer pour le format TFLite
│
├── data/Captured/              # Captures USB MitM
│   ├── mobilenet_v2_1/         # model_parameters.bin + wireshark.json
│   ├── efficientnet_S/
│   └── inception_v1/
│
├── models/                     # Modèles compilés pour Edge TPU (_edgetpu.tflite)
├── original_models/            # Modèles originaux non compilés
│
├── synthetic_models/           # Modèles synthétiques pour identifier les opcodes
│   ├── generators/             # Scripts de génération (un par opération)
│   ├── tflite/                 # Modèles TFLite générés (avant compilation)
│   ├── edgetpu/                # Modèles compilés pour Edge TPU
│   ├── logs/                   # Logs du compilateur edgetpu_compiler
│   └── run_synthetic.sh        # Pipeline complet : générer → compiler → analyser
│
├── output/                     # Instructions extraites des .tflite (JSON)
├── output_wireshark/           # Instructions extraites des captures Wireshark (JSON)
├── output_decoded/             # Instructions décodées en champs bitfield (JSON)
│
├── executable.fbs              # Schéma FlatBuffer du format DWN1
└── README.md
```

## Pipeline d'analyse

### 1. Extraire les instructions depuis un modèle compilé

```bash
python3 app/analyse_tflite.py models/mobilenet_v2_1.0_224_quant_edgetpu.tflite
```

### 2. Extraire les instructions depuis une capture Wireshark

```bash
python3 app/analyse_wireshark.py
```

### 3. Analyser les opcodes

```bash
python3 app/analyse_instructions.py output/mobilenet_v2_1.0_224_quant_edgetpu_exe1_instructions.json
```

### 4. Comparer tflite vs capture USB

```bash
python3 app/compare_instructions.py
```

### 5. Décoder les instructions en champs ISA

```bash
python3 app/decode_instructions.py mobilenet_v2
```

### 6. Pipeline complet des modèles synthétiques

```bash
bash synthetic_models/run_synthetic.sh
```

> Ce script génère les modèles TFLite, les compile pour Edge TPU,

## ISA du chip Beagle

Les instructions font **16 bytes (128 bits)** selon une architecture VLIW.
La structure des champs a été identifiée grâce au dépôt [geohot/edgetpuxray](https://github.com/geohot/edgetpuxray).

| Opcode | Nom | Rôle |
|--------|-----|------|
| `0x00` | SYNC_AVDATA_POP | Cycle d'attente / synchronisation DMA |
| `0x40` | INFEED_GATE | Déclenchement d'un transfert de poids |
| `0x80` | SYNC_AVDATA | Initiation d'un transfert DMA |
| `0xFF` | SYNC_BARRIER | Barrière de synchronisation |
| `0x11` | BRANCH | Instruction de branchement/boucle |
| `0x13` | EXTENDED | Format d'instruction étendu |
| `0xC0` | USB_ACT | Signal de fin d'exécution vers l'hôte |

## Modèles étudiés

| Modèle | Instructions | Transferts de poids | Architecture |
|--------|-------------|---------------------|--------------|
| MobileNet V2 | 629 | 71 | Boucles (0x11 présent) |
| EfficientNet-S | 939 | 113 | Linéaire |
| Inception V1 | 605 | 68 | Boucles (0x11 présent) |

## Limites

La reconstruction complète du modèle depuis la capture USB seule n'est pas possible car :
- Les **métadonnées** (shapes intermédiaires, types d'opérations, paramètres de quantification) restent dans le header DWN1 côté hôte
- Les **bytes 8-11** de certaines instructions sont patchés par le runtime avec des adresses mémoire avant envoi USB
- Conv2D et DepthwiseConv2D produisent des séquences d'opcodes identiques

Ce qu'il est possible d'extraire depuis la capture seule :
- Nombre approximatif de couches avec poids
- Famille architecturale (linéaire vs résiduelle)
- Nombre de tiles TPU utilisés
- Taille relative des blocs de poids par couche

## Références

- [google-coral/libedgetpu](https://github.com/google-coral/libedgetpu) — Runtime Edge TPU
- [google-coral/pycoral](https://github.com/google-coral/pycoral) — API Python Coral
- [geohot/edgetpuxray](https://github.com/geohot/edgetpuxray) — Reverse engineering ISA Beagle
- TPUTrap — Attaque par modification des résultats d'inférence
