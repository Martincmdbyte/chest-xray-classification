"""Optional full training run on a locally supplied, extracted chest X-ray directory."""
from pathlib import Path
import pandas as pd
from splits import index_images, partition
from audit import score
from portfolio_style import write_json

# Change this to the folder containing train/ and test/.
IMAGE_FOLDER = Path("data/raw/chest_xray")
OUTPUT_FOLDER = Path("outputs/xray_retrain")
IMAGE_SIZE = (128, 128)
SEED = 417

def main(root, out):
    import tensorflow as tf
    from tensorflow import keras
    layers = keras.layers
    tf.keras.utils.set_random_seed(SEED)
    fit, valid, test = partition(index_images(root))
    counts = fit.label.value_counts()
    class_weight = {int(k): len(fit) / (2*int(v)) for k,v in counts.items()}
    def dataset(frame, training=False):
        if training:
            frame = frame.sample(frac=1, random_state=SEED)
        ds = tf.data.Dataset.from_tensor_slices((frame.path.astype(str).tolist(), frame.label.astype("int32").to_numpy()))
        def decode(path, label):
            img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            img.set_shape((None,None,3))
            return tf.image.resize(img, IMAGE_SIZE), tf.one_hot(label,2)
        if training:
            ds = ds.shuffle(min(512,len(frame)), seed=SEED, reshuffle_each_iteration=True)
        return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(1)
    fit_ds, val_ds = dataset(fit, True), dataset(valid)
    def fit_stage(model, lr, epochs, patience=None):
        model.compile(optimizer=keras.optimizers.Adam(lr), loss=keras.losses.CategoricalCrossentropy(from_logits=True),
                      metrics=["accuracy"])
        callbacks = [] if patience is None else [keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience, restore_best_weights=True)]
        return model.fit(fit_ds, validation_data=val_ds, class_weight=class_weight,
                         epochs=epochs, callbacks=callbacks, verbose=2).history
    shape = (*IMAGE_SIZE, 3)
    simple = keras.Sequential([keras.Input(shape=shape), layers.Rescaling(1/255), layers.Conv2D(16,3,activation="relu"),
                           layers.MaxPooling2D(), layers.Flatten(), layers.Dense(32,activation="relu"), layers.Dense(2)])
    reg_layers = [keras.Input(shape=shape), layers.Rescaling(1/255), layers.RandomRotation(.02,seed=SEED),
                  layers.RandomTranslation(.03,.03,seed=SEED), layers.RandomZoom(.05,seed=SEED)]
    for filters in (16,32,64):
        reg_layers.extend([layers.Conv2D(filters,3,padding="same",activation="relu",kernel_initializer="he_normal"),layers.MaxPooling2D()])
    regularized = keras.Sequential(reg_layers + [layers.Flatten(), layers.Dense(64,activation="relu"), layers.Dropout(.4,seed=SEED), layers.Dense(2)])
    histories = {"simple":fit_stage(simple,1e-3,3), "regularized":fit_stage(regularized,3e-4,15,3)}
    # The model expects raw 0–255 pixel intensities before ResNet preprocessing.
    base = keras.applications.ResNet50(weights="imagenet", include_top=False, input_shape=shape)
    base.trainable = False
    inputs = keras.Input(shape=shape)
    rotated = layers.RandomRotation(0.02, seed=SEED)(inputs)
    prepared = layers.Lambda(keras.applications.resnet50.preprocess_input)(rotated)
    features = base(prepared, training=False)
    pooled = layers.GlobalAveragePooling2D()(features)
    dropout = layers.Dropout(0.3, seed=SEED)(pooled)
    resnet = keras.Model(inputs, layers.Dense(2)(dropout))
    histories["frozen"] = fit_stage(resnet,1e-3,5,2)
    frozen_loss = resnet.evaluate(val_ds, verbose=0, return_dict=True)["loss"]
    frozen_weights = resnet.get_weights()
    base.trainable = True
    for layer in base.layers[:-10]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer,layers.BatchNormalization):
            layer.trainable = False
    histories["fine"] = fit_stage(resnet,1e-5,5,2)
    fine_loss = resnet.evaluate(val_ds,verbose=0,return_dict=True)["loss"]
    if fine_loss > frozen_loss:
        resnet.set_weights(frozen_weights)
    models = {"simple_cnn":simple, "regularized_cnn":regularized, "resnet50":resnet}
    def probabilities(model, ds):
        return tf.nn.softmax(model.predict(ds,verbose=0),axis=1).numpy()[:,1]
    val_scores = {k:score(valid.label, probabilities(v,val_ds)) for k,v in models.items()}
    selected = max(models, key=lambda k:val_scores[k]["f1"])
    # Test comparisons follow model selection; threshold is fixed at 0.5.
    test_ds = dataset(test)
    table = pd.DataFrame({"label":test.label.to_numpy()})
    test_scores = {}
    for name, model in models.items():
        prob = probabilities(model,test_ds)
        table[name+"_probability"] = prob
        test_scores[name] = score(test.label,prob)
    write_json(out / "run.json", {"split_counts":[len(fit),len(valid),len(test)],
               "selected_on_validation":selected, "validation":val_scores, "test":test_scores,
               "frozen_loss":float(frozen_loss),"fine_loss":float(fine_loss),"histories":histories})
    table.sample(frac=1,random_state=SEED).to_csv(out/"test_scores.csv",index=False)
    models[selected].save_weights(out/"selected.weights.h5")
    print(f"Selected {selected} on validation. Holdout F1: {test_scores[selected]['f1']:.4f}")

if __name__ == "__main__":
    main(IMAGE_FOLDER, OUTPUT_FOLDER)
