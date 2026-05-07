"""Transformers kutubxonasi bilan lokal text-generation sinovi."""

# pipeline: NLP vazifasini tez ishga tushirish uchun yuqori darajadagi API.
from transformers import pipeline

# Bu yerda matn yaratish (text-generation) pipeline ni tanlaymiz.
# model="google/flan-t5-base" - oldindan o'qitilgan model.
summarizer = pipeline(
    "text-generation",
    model="google/flan-t5-base"
)

# Modelga yuboriladigan prompt/matn.
text = """
Quyidagi matnni qisqacha xulosa qil:
Bu agentlar PDF fayllarini o'qiy oladi, ularni tahlil qiladi va foydalanuvchiga kerakli ma'lumotlarni taqdim etadi.
Agentlar, shuningdek, foydalanuvchining savollariga javob berish va PDF fayllaridagi ma'lumotlarni tushunishga yordam berish uchun mo'ljallangan.
"""

# max_new_tokens: javob uzunligi chegarasi.
# do_sample=False: tasodifiylikni o'chirib, barqarorroq javob olish.
result = summarizer(text, max_new_tokens=80, do_sample=False)
print(result[0]["generated_text"])
