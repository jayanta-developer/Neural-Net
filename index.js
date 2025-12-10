import * as tf from '@tensorflow/tfjs';

async function trainAndPlay() {
  const xs = tf.tensor([1, 2, 3, 4]);
  const ys = tf.tensor([2, 4, 6, 8]);


  const model = tf.sequential();
  model.add(tf.layers.dense({ units: 1, inputShape: [1] }));


  model.compile({
    optimizer: tf.train.sgd(0.1),
    loss: 'meanSquaredError'
  });

  console.log("🚀 Training started...");
  await model.fit(xs, ys, {
    epochs: 200,
    callbacks: {
      onEpochEnd: (epoch, logs) => {
        if (epoch % 20 === 0) {
          console.log(`Epoch ${epoch} → loss: ${logs.loss.toFixed(5)}`);
        }
      }
    }
  });

  console.log("Training finished\n");


const randomNumbers = Array.from({ length: 100 }, () =>
  Math.floor(Math.random() * 101)
);
console.log(randomNumbers)
  const inputs = randomNumbers;
  const tensorInputs = tf.tensor(inputs);

  const predictions = model.predict(tensorInputs);
  const results = await predictions.data();

  inputs.forEach((x, i) => {
    console.log(`x = ${x} → predicted y ≈ ${results[i].toFixed(2)}`);
  });


  tf.dispose([tensorInputs, predictions]);
}

trainAndPlay();
