import pandas as pd
from surprise import Dataset, Reader
from surprise.model_selection import train_test_split
from surprise import SVD
from surprise.accuracy import rmse

#Dosyayı okuduk
dosya_yolu = r"C:\Users\havva\Desktop\işbirlikçifiltreleme\otel\hotel_recommendation_dataset.csv"
df = pd.read_csv(dosya_yolu)

#reader ile puan aralığını belirttim.
#kullanıcıların verdiği puanlar 0-10 aralığında.
reader = Reader(rating_scale=(0, 10))

#pandas veri çerçevesini surprise formatına dönüştürdük.
#yalnızca bu üç sutünü kullanırız.
#üç sutünlu veri çerçevesini surprise in anlayabileceği formata dönüştürdük.
data = Dataset.load_from_df(df[['user_id', 'item_id', 'rating']], reader)

# test_size=0.2 verinin %80i model eğitimi %20sini test için ayırır.
#random state ile aynı sonucu tekrar elde etmek için random rastegelilik yazdık.
trainset, testset = train_test_split(data, test_size=0.2, random_state=42)

#modeli eğittik.
model = SVD()#tüm kullanıcılar ile tüm oteller arasında latent ilişki kalıplarını öğreniyor.
#veri setindeki geçmiş puanları kullanarak hangi kullanıcı neyi sevmiş vs.
#matematiksel olarak faktörlere ayırarak öğreniyor.

model.fit(trainset) #modeli eğitim verileriyle eğitiyoruz.
#model hangi kullanıcıların hangi öğeleri sevebileceğini 
#tahmin edebilir hale getirdik.


predictions = model.test(testset)#modelin doğruluğunu test verisi üzerinden ölçüyoruz.
print("\n💡 Test Başarımı (RMSE):")
rmse(predictions) #modelin ne kadar başarılı olduğunu sayısal olarak verir. kök ortalama kare hatası gösterir.
#ne kadar düşük o kadar iyi oludcak şekilde.


user_id = 1
user_items = df[df['user_id'] == user_id]['item_id'].unique()
#kullanıcı 1 in daha önce puan verdiği otelleri aldık.
#kullanıcıya daha önce gösterilenleri tekrar önermemek için.

all_items = df['item_id'].unique() #veri kümesindeki tüm otelleri aldık.
unseen_items = [item for item in all_items if item not in user_items]
#kullanıcının görmediği otellerden olusan liste yaptık.
#sadece bu verilere ait tahmin yapacağız.


predictions = []
for item in unseen_items:
    pred = model.predict(user_id, item)
    predictions.append(pred)

top_recommendations = sorted(predictions, key=lambda x: x.est, reverse=True)[:5]

# en iyi 5 öneriyi yazdırır
for pred in top_recommendations:
    print(f"Öneri: {pred.iid}, Tahmini Puan: {pred.est:.2f}")
