import keras
from icecream import ic

(xr, yr), (xe, ye) = keras.datasets.cifar10.load_data()
xr = (xr / 127.5) - 1
yr = keras.utils.to_categorical(yr)
xe = (xe / 127.5) - 1
ye = keras.utils.to_categorical(ye)

# ic(xr)
# ic(yr)

n = 18
f = 32
filters = [f, 2 * f, 4 * f]

input = keras.layers.Input(shape=(32, 32, 3), name="image_input")

hidden = keras.layers.Conv2D(
    filters=filters[0],
    kernel_size=(3, 3),
    strides=(2, 2),
    padding="same",
)(input)
hidden = keras.layers.BatchNormalization()(hidden)
hidden = keras.layers.Activation("relu")(hidden)

hidden = keras.layers.MaxPooling2D(pool_size=(2, 2))(hidden)

for filter in filters:
    if filter != filters[0]:
        shortcut = keras.layers.MaxPooling2D(pool_size=(2, 2))(hidden)
        shortcut = keras.layers.Conv2D(
            filters=filter, kernel_size=(1, 1), activation="linear"
        )(shortcut)
        hidden = keras.layers.Conv2D(
            filters=filter,
            kernel_size=(3, 3),
            strides=(2, 2),
            padding="same",
        )(hidden)
        hidden = keras.layers.BatchNormalization()(hidden)
        hidden = keras.layers.Activation("relu")(hidden)
        hidden = keras.layers.Conv2D(
            filters=filter,
            kernel_size=(3, 3),
            padding="same",
        )(hidden)
        hidden = keras.layers.BatchNormalization()(hidden)
        hidden = keras.layers.Activation("relu")(hidden)
        hidden = hidden + shortcut
    for _ in range(2 * n):
        shortcut = hidden
        hidden = keras.layers.Conv2D(
            filters=filter,
            kernel_size=(3, 3),
            padding="same",
        )(hidden)
        hidden = keras.layers.BatchNormalization()(hidden)
        hidden = keras.layers.Activation("relu")(hidden)
        hidden = keras.layers.Conv2D(
            filters=filter,
            kernel_size=(3, 3),
            padding="same",
            # kernel_initializer="zeros",
        )(hidden)
        hidden = keras.layers.BatchNormalization()(hidden)
        hidden = keras.layers.Activation("relu")(hidden)
        hidden = hidden + shortcut

hidden = keras.layers.GlobalAveragePooling2D()(hidden)
output = keras.layers.Dense(
    units=keras.ops.shape(yr)[-1], activation="softmax", name="class_output"
)(hidden)

model = keras.models.Model(input, output)

# model.summary(150)

model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=1e-6),
    loss=keras.losses.categorical_crossentropy,
    metrics=[keras.metrics.categorical_accuracy],
)

model.fit(
    xr,
    yr,
    validation_data=(xe, ye),
    epochs=100,
    batch_size=512,
)
