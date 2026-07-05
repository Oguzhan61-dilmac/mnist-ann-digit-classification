#veri setinin hazırlanması ve preprocessing

from keras.datasets import mnist 
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.models import Sequential
from keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D

from keras.models import load_model

import matplotlib.pyplot as plt
import numpy as np
import warnings

warnings.filterwarnings('ignore')

#mnist veri setinin yüklenmesi , eğitim ve test verilerinin ayrılması
(x_train, y_train), (x_test, y_test) = mnist.load_data()
#ilk bir kaç örneği görselleştirme
plt.figure(figsize=(10, 5))
for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i], cmap='gray')
    plt.title(f"index: {i}, Label: {y_train[i]}")
    plt.axis('off')
plt.show()

#veri setini normalize edelim , 0-255 aralığından 0-1 aralığına çekelim
x_train = x_train.reshape(x_train.shape[0], x_train.shape[1], x_train.shape[2], 1).astype('float32') / 255.0
x_test = x_test.reshape(x_test.shape[0], x_test.shape[1], x_test.shape[2], 1).astype('float32') / 255.0


#etiketleri one-hot encoding formatına dönüştürelim
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)


# Ann modelinin oluşturulması ve derlenmesi
model = Sequential()

model.add(Flatten(input_shape=(28, 28, 1)))
model.add(Dense(512, activation='relu'))

model.add(Dense(256, activation='tanh'))
#output layer:10 tane olmak sorunda softmax activation function kullanıyoruz
model.add(Dense(10, activation='softmax'))
model.summary()
#modelin derlenmesi:optimizasyon algoritması olarak adam kullanıyoruz, loss function olarak categorical_crossentropy kullanıyoruz
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Modelin eğitilmesi ve callback'leerin tanımlanması
#Erken durdurma : Eğer validation loss 5 epoch boyunca iyileşmezse eğitimi durdurur 
#Monitör : validation loss'u izler ve iyileşme olmazsa durdurur
#patience : 5 epoch boyunca iyileşme olmazsa durdurur
#restore_best_weights : en iyi ağırlıkları geri yükler
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
#ModelCheckpoint : Modelin en iyi ağırlıklarını kaydeder
#save_best_only : sadece en iyi ağırlıkları kaydeder
model_checkpoint = ModelCheckpoint('aan_best_model.h5', monitor='val_loss', save_best_only=True)
#model training: 10 epoch boyunca eğitim yapıyoruz, batch size 64, validation split %20
# model 60 000 veri setini 60 arlı partlar halinde eğitir ve her epoch sonunda validation seti ile doğrulama yapar
model.fit(x_train, y_train, epochs=10, batch_size=60, validation_split=0.2, callbacks=[early_stopping, model_checkpoint])
#model evaluation , gorselleştirme ve kaydetme

#Modelin değerlendirilmesi
#evaluate fonksiyonu ile test seti üzerinde modelin performansını ölçüyoruz
test_loss, test_accuracy = model.evaluate(x_test, y_test)
print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")

#tranning ve validation loss ve accuracy değerlerini görselleştirme
plt.figure()
plt.plot(model.history.history['accuracy'], label='Training Accuracy')
plt.plot(model.history.history['val_accuracy'], label='Validation Accuracy')
plt.title('ANN Accuracy on MNIST Dataset')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

plt.figure()
plt.plot(model.history.history['loss'], label='Training Loss')   
plt.plot(model.history.history['val_loss'], label='Validation Loss')
plt.title('ANN Loss on MNIST Dataset')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.show()
