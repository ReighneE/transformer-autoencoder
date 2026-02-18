import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import json
import keras
import logging
import numpy as np
import pandas as pd
import tensorflow as tf

from keras.layers import Dense, Input, Embedding, Dropout, LayerNormalization, Layer, MultiHeadAttention, StringLookup
from keras.losses import CategoricalCrossentropy
from keras.models import Sequential
from tensorflow import transpose
from keras.optimizers import Adam
from keras.utils import plot_model
from matplotlib import pyplot as plt
from pathlib import Path


class TransformerEncoderOnly(Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, name, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attn = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = Sequential([Dense(ff_dim, activation="relu"), Dense(embed_dim)])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.names = name

    def call(self, input, masking):
        input = transpose(input, [0, 2, 1])
        attn_output = self.attn(input, input, use_causal_mask=masking)
        output = self.layernorm1(input + attn_output)
        ffn_output = self.ffn(output)
        output_1 = self.layernorm2(output + ffn_output)
        output_1 = transpose(output_1, [0, 2, 1])
        return output_1
    
class TransformerDecoderOnly(Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, name, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attn = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = Sequential([Dense(ff_dim, activation="relu"), Dense(embed_dim)]        )
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.names = name

    def call(self, input):
        input = transpose(input, [0, 2, 1])
        attn_output = self.attn(input, input)
        output = self.layernorm1(input + attn_output)
        ffn_output = self.ffn(output)
        output_1 = self.layernorm2(output + ffn_output)
        output_1 = transpose(output_1, [0, 2, 1])
        return output_1
    
class TransformerEncoderDecoder(Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, name, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attn = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)
        self.ffn = Sequential([Dense(ff_dim, activation="relu"), Dense(embed_dim)])
        self.layernorm1 = LayerNormalization(epsilon=1e-6)
        self.layernorm2 = LayerNormalization(epsilon=1e-6)
        self.names = name

    def call(self, input, context):
        input = transpose(input, [0, 2, 1])
        context = transpose(context, [0, 2, 1])
        attn_output = self.attn(input, context)
        output = self.layernorm1(input + attn_output)
        ffn_output = self.ffn(output)
        output_1 = self.layernorm2(output + ffn_output)
        output_1 = transpose(output_1, [0, 2, 1])
        return output_1


logging.basicConfig(level=logging.INFO)

BATCH_SIZE = 32
NUM_HEADS = 8
MAX_LEN = 512
SEQ_LEN = 256
EMBED_DIM = 128

COMPRESSION_FACTOR = 4
DR_DIM_1 = int(SEQ_LEN/COMPRESSION_FACTOR)
DR_DIM_2 = int(DR_DIM_1/COMPRESSION_FACTOR)

DATASET_SIZE = 250_000
EPOCHS = 18
LEARNING_RATE = 1e-4

RESET_HISTORY = False
RESET_DATASET = False
TEST_MODEL = False

DATA_FILE = '250k_seq_list.csv'
TRAIN_FILE = 'model-traindata'
VAL_FILE = 'model-valdata'
TEST_FILE = 'model-testdata'
VOCAB_FILE = 'model-vocab'
MDL_HIS_FILE = 'model-history.json'

SCRIPT_PATH = Path(__file__)

def main():
    if RESET_DATASET:
        create_dataset()
        logging.info('Data files reset.')

    data = process_dataset()

    model = create_model(data[VOCAB_FILE])
    train_model(model, data)

    if TEST_MODEL:
        test_model(model, data)


def create_dataset():
    df = pd.read_csv(SCRIPT_PATH.with_name(DATA_FILE).absolute())
    df['0'] = df['0'].str.split(',')
    raw_data = df['0'].to_list()
    dataset_size = len(raw_data)
    logging.info('CSV data read.')
    logging.info(f'{dataset_size} sequences found.')
    del df

    seq_data = []
    for seq in raw_data:
        '''
        Each string is extracted from the list, taking the first N characters, then split into individual letters
        N is the max. sequence length (excluding the start and end tokens).
        '''
        seq_data.append(['[STA]'] + list(seq[0][:(SEQ_LEN-2)]) + ['[END]'])
    logging.info('Sequence data extracted.')
    del raw_data

    # Gets the vocabulary from set of unique elements
    vocab = list(set().union(*seq_data))

    # Inserts special tokens into the vocabulary
    special_tokens = [
        '[PAD]',
        '[UNK]',
        '[STA]',
        '[END]'
    ]
    vocab.remove('[STA]')
    vocab.remove('[END]')
    vocab = special_tokens + vocab
    logging.info('Vocabulary created.')

    data_ragged = tf.ragged.constant(seq_data)
    logging.info('Data converted to ragged tensor.')
    del seq_data

    seq_to_token = StringLookup(
        vocabulary  = vocab,
        output_mode = 'int',
        mask_token  = vocab[0],
        oov_token   = vocab[1]
    )

    data_tensor = seq_to_token(data_ragged) # Converts amino acids to integer representations
    data_tensor = data_tensor.to_tensor() # Converts ragged tensor to tf.tensor
    logging.info('Input tensor created.')
    del data_ragged

    train_ds = data_tensor[:int(0.7 * dataset_size)]
    val_ds = data_tensor[int(0.7 * dataset_size):int(0.9 * dataset_size)]
    test_ds = data_tensor[int(0.9 * dataset_size):]
    logging.info('Dataset split into training, validation, and test data.')

    data = {
        TRAIN_FILE: train_ds,
        VAL_FILE: val_ds,
        TEST_FILE: test_ds
    }

    for filename, ds in data.items():
        with open(SCRIPT_PATH.with_name(filename).absolute(), 'w') as f:
            for seq in ds:
                for amino_acid in seq:
                    f.write(f'{amino_acid} ')

                f.write('\n') 
    logging.info('Input tensor written to file.')
    del data

    with open(SCRIPT_PATH.with_name(VOCAB_FILE).absolute(), 'w') as f:
        for item in vocab:
            f.write(f'{item}\n')
    logging.info('Vocabulary written to file.')


class ReversibleEmbedding(Embedding):

    def __init__(
        self,
        input_dim,
        output_dim,
        tie_weights=True,
        embeddings_initializer="uniform",
        embeddings_regularizer=None,
        embeddings_constraint=None,
        mask_zero=False,
        reverse_dtype=None,
        logit_soft_cap=None,
        **kwargs,
    ):
        super().__init__(
            input_dim,
            output_dim,
            embeddings_initializer=embeddings_initializer,
            embeddings_regularizer=embeddings_regularizer,
            embeddings_constraint=embeddings_constraint,
            mask_zero=mask_zero,
            **kwargs,
        )
        self.tie_weights = tie_weights
        self.reverse_dtype = reverse_dtype
        self.logit_soft_cap = logit_soft_cap

    def build(self, inputs_shape=None):
        super().build(inputs_shape)
        if not self.tie_weights:
            self.reverse_embeddings = self.add_weight(
                name="reverse_embeddings",
                shape=(self.output_dim, self.input_dim),
                initializer=self.embeddings_initializer,
                dtype=self.dtype,
            )

    def call(self, inputs, reverse=False):
        if reverse:
            if self.tie_weights:
                kernel = tf.transpose(tf.convert_to_tensor(self.embeddings))
            else:
                kernel = self.reverse_embeddings
            if self.reverse_dtype is not None:
                inputs = tf.cast(inputs, self.reverse_dtype)
                kernel = tf.cast(kernel, self.reverse_dtype)
            logits = tf.matmul(inputs, kernel)
            # Optionally soft-cap logits.
            if self.logit_soft_cap is not None:
                soft_cap = self.logit_soft_cap
                logits = tf.tanh(logits / soft_cap) * soft_cap
            return logits

        return super().call(inputs)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "tie_weights": self.tie_weights,
                "reverse_dtype": self.reverse_dtype,
                "logit_soft_cap": self.logit_soft_cap,
            }
        )
        return config


class PositionEmbedding(Layer):

    def __init__(
        self,
        sequence_length,
        initializer="glorot_uniform",
        **kwargs,
    ):
        super().__init__(**kwargs)
        if sequence_length is None:
            raise ValueError(
                "`sequence_length` must be an Integer, received `None`."
            )
        self.sequence_length = int(sequence_length)
        self.initializer = tf.keras.initializers.get(initializer)

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "sequence_length": self.sequence_length,
                "initializer": tf.keras.initializers.serialize(self.initializer),
            }
        )
        return config

    def build(self, inputs_shape):
        feature_size = inputs_shape[-1]
        self.position_embeddings = self.add_weight(
            name="embeddings",
            shape=[self.sequence_length, feature_size],
            initializer=self.initializer,
            trainable=True,
        )
        self.built = True

    def call(self, inputs, start_index=0, positions=None):
        shape = tf.shape(inputs)
        feature_length = shape[-1]
        sequence_length = shape[-2]
        # trim to match the length of the input sequence, which might be less
        # than the sequence_length of the layer.
        position_embeddings = tf.convert_to_tensor(self.position_embeddings)
        if positions is None:
            position_embeddings = position_embeddings[start_index : start_index + sequence_length, :]

        else:
            # Take care of unbatched `positions`.
            if len(tf.shape(positions)) == 1:
                positions = tf.expand_dims(positions, axis=0)

            position_embeddings = tf.gather(
                position_embeddings, positions, axis=0
            )

        return tf.broadcast_to(position_embeddings, shape)

    def compute_output_shape(self, input_shape):
        return input_shape

def clone_initializer(initializer):
    cfg = tf.keras.initializers.serialize(initializer)
    return tf.keras.initializers.deserialize(cfg)

class TokenAndPositionEmbedding(Layer):

    def __init__(
        self,
        vocabulary_size,
        sequence_length,
        embedding_dim,
        tie_weights=True,
        embeddings_initializer="uniform",
        mask_zero=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if vocabulary_size is None:
            raise ValueError(
                "`vocabulary_size` must be an Integer, received `None`."
            )
        if sequence_length is None:
            raise ValueError(
                "`sequence_length` must be an Integer, received `None`."
            )
        if embedding_dim is None:
            raise ValueError(
                "`embedding_dim` must be an Integer, received `None`."
            )
        self.vocabulary_size = int(vocabulary_size)
        self.sequence_length = int(sequence_length)
        self.embedding_dim = int(embedding_dim)
        self.embeddings_initializer = tf.keras.initializers.get(
            embeddings_initializer
        )
        self.token_embedding = ReversibleEmbedding(
            vocabulary_size,
            embedding_dim,
            tie_weights=tie_weights,
            embeddings_initializer=clone_initializer(
                self.embeddings_initializer
            ),
            mask_zero=mask_zero,
            dtype=self.dtype,
            name="token_embedding",
        )
        self.position_embedding = PositionEmbedding(
            sequence_length=sequence_length,
            initializer=clone_initializer(self.embeddings_initializer),
            dtype=self.dtype,
            name="position_embedding",
        )
        self.supports_masking = self.token_embedding.supports_masking

    def build(self, input_shape):
        input_shape = tuple(input_shape)
        self.token_embedding.build(input_shape)
        self.position_embedding.build(input_shape + (self.embedding_dim,))
        self.built = True

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "vocabulary_size": self.vocabulary_size,
                "sequence_length": self.sequence_length,
                "embedding_dim": self.embedding_dim,
                "embeddings_initializer": tf.keras.initializers.serialize(
                    self.embeddings_initializer
                ),
                "tie_weights": self.token_embedding.tie_weights,
                "mask_zero": self.token_embedding.mask_zero,
            }
        )
        return config

    def call(self, inputs, start_index=0, positions=None):
        embedded_tokens = self.token_embedding(inputs)
        embedded_positions = self.position_embedding(
            embedded_tokens,
            start_index=start_index,
            positions=positions,
        )
        outputs = embedded_tokens + embedded_positions
        return outputs

    def compute_mask(self, inputs, mask=None):
        return self.token_embedding.compute_mask(inputs, mask=mask)

    def compute_output_shape(self, input_shape):
        return tuple(input_shape) + (self.embedding_dim,)


def create_model(vocab):
    # Define all layers before creating model
    embedding_layer = TokenAndPositionEmbedding(
        vocabulary_size = len(vocab),
        sequence_length = SEQ_LEN,
        embedding_dim   = EMBED_DIM
    )


    encoder_1 = TransformerEncoderOnly(EMBED_DIM, NUM_HEADS, int(SEQ_LEN/2), name = "Encoder_1")
    encoder_2 = TransformerEncoderOnly(EMBED_DIM, NUM_HEADS, int(DR_DIM_1/2), name = "Encoder_2")
    encoder_3 = TransformerEncoderOnly(EMBED_DIM, NUM_HEADS, int(DR_DIM_2/2), name = "Encoder_3")

    decoder_1 = TransformerDecoderOnly(EMBED_DIM, NUM_HEADS, ff_dim= int(SEQ_LEN/2), name = "Decoder_1")
    decoder_2 = TransformerDecoderOnly(EMBED_DIM, NUM_HEADS, ff_dim= int(DR_DIM_1/2), name = "Decoder_2")
    decoder_3 = TransformerEncoderDecoder(EMBED_DIM, NUM_HEADS, ff_dim= int(DR_DIM_2/2), name = "Decoder_3")


    # Create the model using functional API
    inputs = Input(shape=(SEQ_LEN,), name="Input")

    input_embedded = embedding_layer(inputs)
    input_embedded = transpose(input_embedded, [0, 2, 1])

    layer_1 = input_embedded
    layer_1_transformed = encoder_1(layer_1, masking=False)

    layer_2 = Dense(DR_DIM_1, activation="relu", name="Dense_1")(layer_1_transformed)
    layer_2_transformed = encoder_2(layer_2, masking=False)

    layer_3 = Dense(DR_DIM_2, activation="relu", name="Dense_2")(layer_2_transformed)
    layer_3_transformed = encoder_3(layer_3, masking=False)

    inputs_mask = Input(shape=(SEQ_LEN,), name="Input_To_Be_Masked")

    input_mask_embedded = embedding_layer(inputs_mask)
    input_mask_embedded = transpose(input_mask_embedded, [0, 2, 1])

    layer_mask_1 = input_mask_embedded
    layer_mask_1_transformed = encoder_1(layer_mask_1, masking=True)

    layer_mask_2 = Dense(DR_DIM_1, activation="relu", name="Dense_1_Masked")(layer_mask_1_transformed)
    layer_mask_2_transformed = encoder_2(layer_mask_2, masking=True)

    layer_mask_3 = Dense(DR_DIM_2, activation="relu", name="Dense_2_Masked")(layer_mask_2_transformed)
    layer_mask_3_transformed = encoder_3(layer_mask_3, masking=True)

    layer_4 = layer_3_transformed
    layer_mask_4 = layer_mask_3_transformed
    layer_4_transformed = decoder_3(layer_4, layer_mask_4)

    layer_5 = Dense(DR_DIM_1, activation="relu", name="Dense_3")(layer_4_transformed)
    layer_5_transformed = decoder_2(layer_5)

    layer_6 = Dense(SEQ_LEN, activation="relu", name="Dense_4")(layer_5_transformed)
    layer_6_transformed = decoder_1(layer_6)

    output_embedded = transpose(layer_6_transformed, [0, 2, 1])

    outputs = Dense(len(vocab), activation="softmax", name="Final_Dense")(output_embedded)

    # Compiling the model
    model = keras.Model(
        inputs=[inputs, inputs_mask],
        outputs=outputs
    )

    return model

    # plot_model(
    #     model,
    #     "test-model.png",
    #     show_shapes=True,
    #     show_layer_names=True,
    #     rankdir='TB'
    # )


def process_dataset():
    data = {
        TRAIN_FILE: [0.7, ],
        VAL_FILE: [0.2, ],
        TEST_FILE: [0.1, ],
    }

    # Read data from file
    for filename in data:
        df = pd.read_csv(SCRIPT_PATH.with_name(filename).absolute(), sep=' ', header=None)
        df = df.iloc[:, :-1]
        df = tf.convert_to_tensor(df)
        data[filename].append(df)

    # Read vocabulary from file
    with open(SCRIPT_PATH.with_name(VOCAB_FILE).absolute(), 'r') as f:
        vocab = f.read().split('\n')
        vocab.pop()

    for file, item in data.items():
        data_array = item[1].numpy()
        data_array = np.roll(data_array, -1, axis=1)
        data_array[:, -1] = 0
        data_array = data_array[:(int(DATASET_SIZE*item[0])), :SEQ_LEN]
        item[1] = data_array

        target_array = np.zeros((int(DATASET_SIZE*item[0]), SEQ_LEN, len(vocab)), dtype=int)

        seq_pos = 0
        aa_pos = 0
        for seq in data_array:
            for amino_acid in seq:
                target_array[seq_pos, aa_pos, amino_acid] = 1
                aa_pos += 1
            aa_pos = 0
            seq_pos += 1
        logging.info('Target data tensor created.')

        data[file].append(target_array)

    # Insert vocabulary into data dictionary
    data[VOCAB_FILE] = vocab

    return data

def test_model(model, data):
    test_ds = data[TEST_FILE][1]
    test_true = data[TEST_FILE][2]

    opt = Adam(learning_rate=LEARNING_RATE)
    ckpt = tf.train.Checkpoint(optimizer=opt, model=model)
    manager = tf.train.CheckpointManager(ckpt, (str(SCRIPT_PATH.parent) + '/ckpt'), max_to_keep=3)

    ckpt.restore(manager.latest_checkpoint)
    if manager.latest_checkpoint:
        logging.info(f'Restored from {manager.latest_checkpoint}')
    else:
        logging.info('Model not found.')
        return

    model.evaluate(
        x = {"Input": test_ds, "Input_To_Be_Masked": test_ds},
        y = test_true,
        batch_size = BATCH_SIZE
    )


def train_model(model, data):
    train_ds = data[TRAIN_FILE][1]
    val_ds = data[VAL_FILE][1]

    train_true = data[TRAIN_FILE][2]
    val_true = data[VAL_FILE][2]

    opt = Adam(learning_rate=LEARNING_RATE)
    ckpt = tf.train.Checkpoint(optimizer=opt, model=model)
    manager = tf.train.CheckpointManager(ckpt, (str(SCRIPT_PATH.parent) + '/ckpt'), max_to_keep=3)

    model.summary()

    model.compile(
        optimizer=opt,
        loss=CategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    ckpt_reset = False
    if not RESET_HISTORY:
        ckpt.restore(manager.latest_checkpoint)
        if manager.latest_checkpoint:
            logging.info(f'Restored from {manager.latest_checkpoint}')
        else:
            logging.info('Initializing model from scratch')
            ckpt_reset = True
    else:
        logging.info('Resetting model checkpoints')
    
    for epoch in range(EPOCHS):
        history = model.fit(
            x = {"Input": train_ds, "Input_To_Be_Masked": train_ds},
            y = train_true,
            batch_size = BATCH_SIZE,
            epochs = 1,
            validation_data = ({"Input": val_ds, "Input_To_Be_Masked": val_ds}, val_true)
        )
        save_path = manager.save()
        logging.info(f'Saved checkpoint for epoch {epoch} at: {save_path}')

        if epoch == 0 and (RESET_HISTORY or ckpt_reset):
            model_scores = history.history
            with open(SCRIPT_PATH.with_name(MDL_HIS_FILE).absolute(), 'w') as f:
                    json.dump(history.history, f)
        else:
            try:
                model_scores = {}
                with open(SCRIPT_PATH.with_name(MDL_HIS_FILE).absolute(), 'r') as f:
                    model_scores = json.load(f)

                for key, values in history.history.items():
                    for value in values:
                        model_scores[key].append(value)

                with open(SCRIPT_PATH.with_name(MDL_HIS_FILE).absolute(), 'w') as f:
                    json.dump(model_scores, f)
            except:
                print('File not found. Writing a new JSON file.')
                with open(SCRIPT_PATH.with_name(MDL_HIS_FILE).absolute(), 'w') as f:
                    json.dump(history.history, f)

    plt.figure(1)
    plt.plot(model_scores['accuracy'])
    plt.plot(model_scores['val_accuracy'])
    plt.title('model accuracy')
    plt.ylabel('accuracy')
    plt.xlabel('epoch')
    plt.legend(['train', 'val'], loc='upper left')

    plt.figure(2)
    plt.plot(model_scores['loss'])
    plt.plot(model_scores['val_loss'])
    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend(['train', 'val'], loc='upper left')

    plt.show()

main()

tf.keras.backend.clear_session(
    free_memory=True
)