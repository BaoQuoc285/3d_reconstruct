# Chạy trong kernel VM qua `colab exec -f`: giải nén /content/code.tgz vào /content/code (xóa bản cũ).
import os
import shutil
import tarfile

CODE = "/content/code"
if os.path.isdir(CODE):
    shutil.rmtree(CODE)
os.makedirs(CODE)
with tarfile.open("/content/code.tgz") as tf:
    tf.extractall(CODE, filter="data")
print("unpacked:", sorted(os.listdir(CODE)))
