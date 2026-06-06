import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_autoencoder(input_dim, encoder_layers=[16, 8, 4]):
    """
    Builds a symmetric Autoencoder model.
    encoder_layers: list of neurons for the encoder.
    The decoder will be the reverse of the encoder.
    """
    # Encoder
    input_layer = layers.Input(shape=(input_dim,))
    x = input_layer
    for units in encoder_layers:
        x = layers.Dense(units, activation='relu')(x)

    # Bottleneck is the last layer in encoder_layers
    bottleneck = x

    # Decoder
    # Reverse the encoder layers excluding the bottleneck if needed,
    # but for simplicity we just mirror the list (excluding bottleneck)
    decoder_layers = encoder_layers[::-1][1:]
    # Add the input dimension as the final layer
    full_decoder_layers = decoder_layers + [input_dim]

    x = bottleneck
    for units in full_decoder_layers[:-1]:
        x = layers.Dense(units, activation='relu')(x)

    output_layer = layers.Dense(full_decoder_layers[-1], activation='sigmoid')(x)

    autoencoder = keras.Model(inputs=input_layer, outputs=output_layer)
    autoencoder.compile(optimizer='adam', loss='mse')

    return autoencoder
