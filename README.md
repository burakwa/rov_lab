# ROV Lab – Underwater Robotics Simulation Laboratory

ROV Lab, uzaktan kumandalı su altı araçlarının (Remotely Operated Vehicle) yazılım mimarisini, sensör sistemlerini, görüntü işleme süreçlerini ve hareket kontrol mekanizmalarını öğrenmek ve simüle etmek amacıyla geliştirilen bir araştırma ve geliştirme projesidir.

Projenin temel amacı, herhangi bir fiziksel donanıma ihtiyaç duymadan sanal bir ROV ortamı oluşturarak su altı robotlarının çalışma prensiplerini yazılım üzerinden deneyimlemektir.

## Project Objectives

- **Sensor Simulation:** Basınç, derinlik, IMU, sıcaklık ve batarya sensörlerinin sanal olarak modellenmesi.
- **Communication Protocols:** I²C, UART ve MAVLink gibi haberleşme protokollerinin çalışma mantığının incelenmesi ve simülasyonu.
- **Sensor Fusion & Filtering:** Sensör verilerinin filtrelenmesi, gürültünün azaltılması ve anlamlı ölçümlere dönüştürülmesi.
- **Underwater Computer Vision:** OpenCV kullanarak su altı görüntülerinde renk düzeltme, bulanıklık azaltma ve görüntü iyileştirme işlemleri.
- **Object Detection:** Kamera görüntülerinden hedef ve engel tespiti, tespit edilen nesnelerin konum bilgilerinin üretilmesi.
- **Thruster Modeling:** PWM, itki (thrust), akım ve voltaj arasındaki ilişkinin modellenmesi.
- **Battery Analysis:** Motorların güç tüketiminin hesaplanması ve tahmini çalışma süresinin analiz edilmesi.
- **Data Logging & Visualization:** Sensör, kamera ve motor verilerinin kaydedilmesi, analiz edilmesi ve grafiklerle görselleştirilmesi.

## Development Approach

Proje, modüler bir yazılım mimarisiyle ve aşamalı geliştirme yaklaşımıyla tasarlanmaktadır. İlk aşamada Python tabanlı sentetik veri üretimi ve simülasyon altyapısı kullanılacak, ilerleyen aşamalarda MAVLink, ArduSub SITL ve ROS 2/Gazebo gibi araçlarla daha kapsamlı simülasyon ve entegrasyon çalışmaları gerçekleştirilecektir.

## Main Technologies

- Python
- NumPy & SciPy
- OpenCV
- PyTorch
- MAVLink / pymavlink
- ArduSub SITL
- ROS 2 & Gazebo
- Matplotlib
- Pandas

## Project Status

Currently under development. The initial focus is on building a hardware-independent simulation environment and understanding the fundamental software components of underwater robotic systems.

**ROV Lab aims to provide a practical learning environment for underwater robotics, embedded systems, control engineering, and computer vision.**