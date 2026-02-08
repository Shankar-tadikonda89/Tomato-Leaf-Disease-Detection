import os, json, math
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D,
                                     Dense, Dropout, BatchNormalization, LeakyReLU, concatenate,
                                     Reshape, Multiply, Add)
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import (ModelCheckpoint, ReduceLROnPlateau, EarlyStopping,
                                        CSVLogger, Callback)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             precision_score, recall_score, f1_score, log_loss,
                             roc_auc_score, roc_curve, auc)
from tensorflow.keras.utils import to_categorical

# --- SETTINGS ---
BASE_PATH = r"C:\Users\hp\Downloads\tempdataset1"
TRAIN_DIR = os.path.join(BASE_PATH, "train")
VAL_DIR = os.path.join(BASE_PATH, "val")
TEST_DIR = os.path.join(BASE_PATH, "test")

SAVE_PATH = r"C:\Users\hp\Downloads\AlexNet_Hybrid_ResultsV3"
os.makedirs(SAVE_PATH, exist_ok=True)

BEST_WEIGHTS = os.path.join(SAVE_PATH, "AlexNet_Hybrid_best.keras")
TRAIN_STATE_FILE = os.path.join(SAVE_PATH, "training_state.json")
CSV_LOG = os.path.join(SAVE_PATH, "training_log.csv")

CLASS_NAMES = ["Tomato___Bacterial_spot","Tomato___Early_blight","Tomato___Late_blight", 
               "Tomato___Leaf_Mold", "Tomato___Septoria_leaf_spot", 
               "Tomato___Spider_mites Two-spotted_spider_mite", "Tomato___Target_Spot", 
               "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato___Tomato_mosaic_virus", 
               "Tomato___healthy"]

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 100

# --- DATA AUGMENTATION ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.7, 1.3],
    fill_mode="nearest"
)
val_test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=True
)
valid_generator = val_test_datagen.flow_from_directory(
    VAL_DIR, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', shuffle=False
)
test_generator = val_test_datagen.flow_from_directory(
    TEST_DIR, target_size=IMG_SIZE, batch_size=1, class_mode='categorical', shuffle=False
)

# --- CLASS WEIGHTS ---
y_train_classes = train_generator.classes
unique_classes = np.unique(y_train_classes)
class_weights_array = compute_class_weight('balanced', classes=unique_classes, y=y_train_classes)
class_weight = {int(k): float(v) for k, v in zip(unique_classes, class_weights_array)}

# --- MODEL BLOCKS ---
def inception_block(x, filters_1x1=64, filters_3x3=64, filters_5x5=32, filters_pool_proj=32):
    # 1x1 conv
    b1 = Conv2D(filters_1x1, (1,1), padding='same', activation=None)(x)
    b1 = LeakyReLU(0.1)(b1)
    b1 = BatchNormalization()(b1)

    # 3x3 conv
    b3 = Conv2D(filters_3x3, (1,1), padding='same', activation=None)(x)
    b3 = LeakyReLU(0.1)(b3)
    b3 = BatchNormalization()(b3)
    b3 = Conv2D(filters_3x3, (3,3), padding='same', activation=None)(b3)
    b3 = LeakyReLU(0.1)(b3)
    b3 = BatchNormalization()(b3)

    # 5x5 conv
    b5 = Conv2D(filters_5x5, (1,1), padding='same', activation=None)(x)
    b5 = LeakyReLU(0.1)(b5)
    b5 = BatchNormalization()(b5)
    b5 = Conv2D(filters_5x5, (5,5), padding='same', activation=None)(b5)
    b5 = LeakyReLU(0.1)(b5)
    b5 = BatchNormalization()(b5)

    # Pool branch
    pool = MaxPooling2D((3,3), strides=(1,1), padding='same')(x)
    pool = Conv2D(filters_pool_proj, (1,1), padding='same', activation=None)(pool)
    pool = LeakyReLU(0.1)(pool)
    pool = BatchNormalization()(pool)

    # Concatenate
    out = concatenate([b1, b3, b5, pool], axis=-1)
    
    # Residual connection
    if x.shape[-1] == out.shape[-1]:
        out = Add()([x, out])
    return out

def se_block(x, reduction=16):
    channels = int(x.shape[-1])
    se = GlobalAveragePooling2D()(x)
    se = Dense(max(1, channels // reduction), activation='relu')(se)
    se = Dense(channels, activation='sigmoid')(se)
    se = Reshape((1,1,channels))(se)
    return Multiply()([x, se])

def build_hybrid_model(input_shape=(128,128,3), num_classes=len(CLASS_NAMES)):
    inp = Input(shape=input_shape)
    
    # --- AlexNet backbone ---
    x = Conv2D(96, (11,11), strides=(4,4), padding='same', activation=None)(inp)
    x = LeakyReLU(0.1)(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((3,3), strides=(2,2))(x)
    
    x = Conv2D(256, (5,5), padding='same', activation=None)(x)
    x = LeakyReLU(0.1)(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((3,3), strides=(2,2))(x)
    
    x = Conv2D(384, (3,3), padding='same', activation=None)(x)
    x = LeakyReLU(0.1)(x)
    x = BatchNormalization()(x)
    
    x = Conv2D(384, (3,3), padding='same', activation=None)(x)
    x = LeakyReLU(0.1)(x)
    x = BatchNormalization()(x)
    
    x = Conv2D(256, (3,3), padding='same', activation=None)(x)
    x = LeakyReLU(0.1)(x)
    x = BatchNormalization()(x)
    x = MaxPooling2D((3,3), strides=(2,2))(x)
    
    # --- Hybrid blocks ---
    x = inception_block(x, filters_1x1=128, filters_3x3=128, filters_5x5=64, filters_pool_proj=64)
    x = se_block(x)
    x = MaxPooling2D((3,3), strides=(2,2))(x)
    
    x = inception_block(x, filters_1x1=192, filters_3x3=192, filters_5x5=96, filters_pool_proj=96)
    x = se_block(x)
    x = GlobalAveragePooling2D()(x)
    
    # --- Classifier ---
    x = Dense(1024, activation=None, kernel_regularizer=tf.keras.regularizers.l2(1e-3))(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.1)(x)
    x = Dropout(0.5)(x)
    
    x = Dense(256, activation=None, kernel_regularizer=tf.keras.regularizers.l2(1e-3))(x)
    x = BatchNormalization()(x)
    x = LeakyReLU(0.1)(x)
    x = Dropout(0.5)(x)
    
    out = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

model = build_hybrid_model(input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
model.summary()

# --- TRAIN STATE CALLBACK ---
class TrainingStateCallback(tf.keras.callbacks.Callback):
    def __init__(self, state_path):
        self.state_path = state_path
    def on_epoch_end(self, epoch, logs=None):
        with open(self.state_path, "w") as f:
            json.dump({"last_epoch": int(epoch) + 1}, f)

# --- DETECT LAST EPOCH ---
initial_epoch = 0
if os.path.exists(TRAIN_STATE_FILE):
    with open(TRAIN_STATE_FILE, "r") as f:
        state = json.load(f)
        initial_epoch = int(state.get("last_epoch", 0))
        print(f"Resuming training from epoch {initial_epoch}")

# --- LOAD PREVIOUS BEST WEIGHTS ---
if os.path.exists(BEST_WEIGHTS):
    model.load_weights(BEST_WEIGHTS)
    print("Loaded previous best weights.")

# --- CALLBACKS ---
callbacks = [
    ModelCheckpoint(BEST_WEIGHTS, monitor='val_accuracy', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=4, verbose=1, min_lr=1e-6),
    EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
    CSVLogger(CSV_LOG, append=True),
    TrainingStateCallback(TRAIN_STATE_FILE)
]

# --- TRAIN ---
history = model.fit(
    train_generator,
    steps_per_epoch=math.ceil(train_generator.samples / BATCH_SIZE),
    validation_data=valid_generator,
    validation_steps=math.ceil(valid_generator.samples / BATCH_SIZE),
    epochs=EPOCHS,
    initial_epoch=initial_epoch,
    callbacks=callbacks,
    class_weight=class_weight
)

# --- EVALUATION ---
if os.path.exists(BEST_WEIGHTS):
    model.load_weights(BEST_WEIGHTS)

test_generator.reset()
y_pred_probs = model.predict(test_generator, verbose=1)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_generator.classes

idx_to_class = {v: k for k, v in test_generator.class_indices.items()}
target_names = [idx_to_class[i] for i in range(len(idx_to_class))]

print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=target_names))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
            xticklabels=target_names, yticklabels=target_names)
plt.ylabel('True label')
plt.xlabel('Predicted label')
plt.title('Inception+SE-AlexNet: Confusion Matrix (Test Set)')
plt.show()

# --- ADVANCED METRICS & ROC ---
y_true_onehot = to_categorical(y_true, num_classes=len(CLASS_NAMES))

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
logloss = log_loss(y_true_onehot, y_pred_probs)
auc_roc = roc_auc_score(y_true_onehot, y_pred_probs, average='weighted', multi_class='ovr')

# Sensitivity & Specificity
sensitivity = np.diag(cm) / np.sum(cm, axis=1)
specificity = []
for i in range(len(cm)):
    tn = np.sum(np.delete(np.delete(cm, i, axis=0), i, axis=1))
    fp = np.sum(np.delete(cm, i, axis=0)[:, i])
    specificity.append(tn / (tn + fp) if (tn + fp) != 0 else 0)
sensitivity_avg = np.mean(sensitivity)
specificity_avg = np.mean(specificity)
mse = np.mean((y_pred - y_true) ** 2)

print(f"\nAccuracy: {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall (Sensitivity): {recall*100:.2f}%")
print(f"F1 Score: {f1*100:.2f}%")
print(f"Sensitivity (Average): {sensitivity_avg*100:.2f}%")
print(f"Specificity (Average): {specificity_avg*100:.2f}%")
print(f"MSE: {mse:.4f}")
print(f"LogLoss: {logloss:.4f}")
print(f"AUC-ROC: {auc_roc:.4f}")

plt.figure(figsize=(12,10))
for i in range(len(CLASS_NAMES)):
    fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_pred_probs[:, i])
    roc_auc_val = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f'{CLASS_NAMES[i]} (AUC = {roc_auc_val:.2f})')
plt.plot([0,1],[0,1],'k--', lw=2)
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Inception+SE-AlexNet: ROC Curve per Class')
plt.legend(loc='lower right')
plt.show()
