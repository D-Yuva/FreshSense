import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from model import get_model, CLASSES
import os

def train_model(data_dir, epochs=10, batch_size=32):
    """
    Trains the model on the fruit freshness dataset.
    Expects data_dir to contain 'train' and 'val' subdirectories
    with 'Fresh', 'Medium', and 'Rotten' folders.
    """
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=(224, 224),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )

    model = get_model(num_classes=2)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    # In a real scenario, use callbacks like EarlyStopping and ModelCheckpoint
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        'backend/freshness_model.h5', 
        save_best_only=True, 
        monitor='val_loss'
    )

    print(f"Starting training for {epochs} epochs...")
    model.fit(
        train_generator,
        epochs=epochs,
        validation_data=validation_generator,
        callbacks=[checkpoint]
    )
    
    model.save('backend/freshness_model.h5')
    print("Model saved to backend/freshness_model.h5")

if __name__ == "__main__":
    # Example usage: python train.py --data_dir ./data
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True, help="Path to dataset directory")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for training")
    args = parser.parse_args()
    
    if os.path.exists(args.data_dir):
        train_model(args.data_dir, epochs=args.epochs, batch_size=args.batch_size)
    else:
        print(f"Error: Directory {args.data_dir} not found.")
