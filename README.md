# MNIST Yapay Sinir Ağı ile Rakam Sınıflandırma

## Proje adı

MNIST ANN Digit Classification

## Projenin amacı

Bu proje, MNIST veri seti kullanılarak el yazısı rakamları 0-9 arasında sınıflandıran basit bir Yapay Sinir Ağı modelidir. Model, Keras ve TensorFlow kullanılarak geliştirilmiştir. Projede veri ön işleme, one-hot encoding, model eğitimi, erken durdurma, en iyi modelin kaydedilmesi ve accuracy/loss grafiklerinin görselleştirilmesi adımları bulunmaktadır.

## Kullanılan teknolojiler

- Python
- TensorFlow
- Keras
- Matplotlib
- NumPy

## Veri seti

Projede Keras ile birlikte gelen MNIST veri seti kullanılmaktadır. MNIST, 28x28 piksel boyutunda gri tonlamalı el yazısı rakam görüntülerinden oluşur. Veri seti `keras.datasets.mnist` modülü üzerinden otomatik olarak yüklenir ve eğitim/test kümelerine ayrılır.

## Model mimarisi

Model `Sequential` API ile oluşturulmuş basit bir yapay sinir ağıdır:

- `Flatten`: 28x28 piksel görüntüleri tek boyutlu vektöre dönüştürür.
- `Dense(512, activation='relu')`: İlk tam bağlı gizli katmandır.
- `Dense(256, activation='tanh')`: İkinci tam bağlı gizli katmandır.
- `Dense(10, activation='softmax')`: 0-9 arasındaki rakam sınıfları için çıktı katmanıdır.

Model `adam` optimizasyon algoritması, `categorical_crossentropy` kayıp fonksiyonu ve `accuracy` metriği ile derlenmiştir.

## Kurulum

Windows PowerShell üzerinde aşağıdaki komutları çalıştırarak projeyi kurabilirsiniz:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

## Çalıştırma

Kurulum tamamlandıktan sonra proje ana dosya üzerinden çalıştırılır:

```powershell
python main.py
```

Program çalıştığında MNIST veri seti yüklenir, örnek görüntüler gösterilir, model eğitilir ve test seti üzerinde değerlendirme yapılır.

## Eğitim süreci

Eğitim sürecinde veriler 0-1 aralığına normalize edilir ve etiketler one-hot encoding formatına dönüştürülür. Model 10 epoch için eğitilir, ancak `EarlyStopping` callback'i validation loss iyileşmediğinde eğitimi erken durdurabilir. `ModelCheckpoint` callback'i validation loss değerine göre en iyi modeli `aan_best_model.h5` adıyla kaydeder.

`aan_best_model.h5` bir eğitim çıktısı olduğu için `.gitignore` ile GitHub'a yüklenmez.

## Sonuçların görselleştirilmesi

Eğitim sonunda test kaybı ve test doğruluğu terminale yazdırılır:

```text
Test Loss: ...
Test Accuracy: ...
```

Ayrıca eğitim ve doğrulama metrikleri Matplotlib ile görselleştirilir:

- Training Accuracy / Validation Accuracy grafiği
- Training Loss / Validation Loss grafiği

Grafikler `plt.show()` ile ekranda görüntülenir.

## Proje yapısı

```text
project/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## GitHub açıklaması

Keras ve TensorFlow kullanılarak MNIST veri seti üzerinde geliştirilmiş el yazısı rakam sınıflandırma yapay sinir ağı projesi.
