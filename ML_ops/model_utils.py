import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Layer

@keras.utils.register_keras_serializable()
class AttentionLayer(Layer):
    def __init__(self, units=32, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.W = self.add_weight(shape=(input_shape[-1], self.units),
                                 initializer="glorot_uniform",
                                 name="W")
        self.b = self.add_weight(shape=(self.units,), initializer="zeros", name="b")
        self.v = self.add_weight(shape=(self.units, 1),
                                 initializer="glorot_uniform", name="v")
        super(AttentionLayer, self).build(input_shape)

    def call(self, inputs, mask=None):
        score = tf.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        score = tf.tensordot(score, self.v, axes=1)
        score = tf.squeeze(score, axis=-1)

        if mask is not None:
            minus_inf = -1e9
            score = tf.where(mask, score, minus_inf)

        alpha = tf.nn.softmax(score, axis=-1)
        alpha_expanded = tf.expand_dims(alpha, axis=-1)
        context = tf.reduce_sum(inputs * alpha_expanded, axis=1)
        return context

    def get_config(self):
        config = super(AttentionLayer, self).get_config()
        config.update({"units": self.units})
        return config

def load_model_safe(path):
    """
    Load a Keras model with the custom AttentionLayer registered.

    Raises RuntimeError if the model cannot be loaded, rather than returning
    None — which would cause a confusing AttributeError downstream when
    model.predict() is called on a None object.
    """
    try:
        model = keras.models.load_model(
            path,
            custom_objects={'AttentionLayer': AttentionLayer}
        )
        print("Model loaded successfully.")
        return model
    except Exception as e:
        raise RuntimeError(
            f"Failed to load model from '{path}'. "
            f"Ensure the file exists and is a valid Keras model.\n"
            f"Original error: {e}"
        )
