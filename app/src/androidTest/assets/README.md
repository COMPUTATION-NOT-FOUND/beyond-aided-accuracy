# Instrumented test assets

`synthetic.tflite` and `synthetic.json` are a two class model trained on the GPU on solid red and blue synthetic images and exported under WSL on 2026-09-20. It exists so LiteRtRecogniserTest can prove loading, the digest check, preprocessing and inference on a real device. It is not a currency model and it never ships. `tampered.json` points at the same model file with a wrong digest so the refusal path is tested without a second copy.
`named.json` points at the same model with Urdu names for one class and a high threshold, so the metadata reader is tested on the fields Product mode needs, D-034.
`coffee.jpg` is the coffee sample from scikit-image 0.25, CC0, a cup of coffee on a table. LiteRtDetectorTest runs the shipped detector on it, P4-13.
