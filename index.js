import * as tf from '@tensorflow/tfjs';

// Training data
const xs = tf.tensor([1, 2, 3, 4]);
const ys = tf.tensor([2, 4, 6, 8]);

// Create model
const model = tf.sequential();

// One dense layer
model.add(
  tf.layers.dense({
    units: 1,
    inputShape: [1]
  })
);

// Compile model
model.compile({
  optimizer: 'sgd',
  loss: 'meanSquaredError'
});

// Train model
await model.fit(xs, ys, { epochs: 200 });

// Predict
const result = model.predict(tf.tensor([5]));
result.print(); // close to 10
