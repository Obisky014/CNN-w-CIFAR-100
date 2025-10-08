# CNN-w-CIFAR-100
A work on understanding CNN models with CIFAR-100
Project Overview

This project focused on building and training a Convolutional Neural Network (CNN) on the CIFAR-100 dataset, a challenging image classification dataset consisting of 60,000 color images (32×32 pixels) across 100 fine-grained object categories.

The goal was to correctly classify images into one of the 100 categories using a custom CNN architecture implemented in TensorFlow/Keras.

Challenges Faced and Debugging Journey
## 1. Dataset Loading & File Path Errors

Initially, loading CIFAR-100 manually using pickle caused repeated FileNotFoundError issues:

meta_path = os.path.expanduser(os.path.join('~', '.keras', 'datasets', 'cifar-100-python', 'meta'))


This path often failed because TensorFlow’s get_file() function extracts datasets differently depending on the environment and version.

Solution:

We implemented a robust fallback system that checked multiple potential paths for the meta file:

possible_paths = [
    os.path.join(dataset_path, "meta"),
    os.path.join(dataset_path, "cifar-100-python", "meta"),
    os.path.join(os.path.expanduser("~"), ".keras", "datasets", "cifar-100-python", "meta"),
]


This eliminated all file path errors and allowed successful retrieval of class names from the meta data.

## 2. TensorFlow Integration

After fixing dataset access, we loaded the dataset directly using TensorFlow:

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar100.load_data(label_mode="fine")


This ensured proper data format and labeling while making the training pipeline more stable.

## 3. Model Construction

A CNN was built using:

Multiple Conv2D and MaxPooling2D layers for feature extraction

Dropout layers to prevent overfitting

A Dense softmax layer for classification across 100 categories

## 4. Regularization and Early Stopping

To improve training stability, we implemented Early Stopping, monitoring validation loss:

from tensorflow.keras.callbacks import EarlyStopping
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)


This prevented overtraining and automatically restored the model’s best-performing weights.

## 5. Results
Metric	Value
Training Dataset Size	50,000 images
Testing Dataset Size	10,000 images
Optimizer	Adam
Epochs (stopped early)	23
Final Test Accuracy	0.3944 (≈39.4%)
Validation Strategy	EarlyStopping based on validation loss

This performance aligns with expected results for a baseline CNN trained on CIFAR-100 without transfer learning or heavy data augmentation.

## 6. Visualization

A 5×5 grid of random training images with corresponding class labels was displayed using Matplotlib:

plt.figure(figsize=(10, 10))
for i in range(25):
    idx = np.random.randint(0, len(x_train))
    plt.subplot(5, 5, i + 1)
    plt.imshow(x_train[idx])
    plt.title(class_names[int(y_train[idx])], fontsize=8)
    plt.axis("off")
plt.tight_layout()
plt.show()

Summary of Key Learnings
Stage	Insight
Dataset Handling	The CIFAR-100 meta file path varies across setups — using flexible path detection prevents errors.
Model Training	Early stopping ensures generalization and avoids overfitting.
Performance	A baseline CNN achieving ~39% accuracy on CIFAR-100 is a strong foundation for further improvements.
Next Steps	Add data augmentation, batch normalization, or transfer learning for 50–80% accuracy.
 Conclusion

This project demonstrated how to:

Properly handle CIFAR-100 dataset loading in TensorFlow

Build and train a CNN architecture from scratch

Implement early stopping for optimized model generalization

Achieve 39.44% test accuracy, establishing a solid benchmark for further enhancement.
