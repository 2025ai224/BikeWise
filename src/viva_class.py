import pandas as pd
import streamlit as st

from src.performance_page import PARAMS_PATH, TRIALS_PATH, find, read_json
from src.predict_page import load_dataset
from src.viva_choices import get_code



def get_values():
    """Read every number of this page from the project files."""

    bike_df = load_dataset()
    features = [column for column in bike_df.columns if column != "cnt"]
    inputs = len(features)
    hidden = read_json(PARAMS_PATH)["hidden_size"]
    batch = int(find("src/train.py", r"BATCH_SIZE = (\d+)"))
    epochs = int(find("src/train.py", r"EPOCHS = (\d+)"))
    train_part = float(find("src/data_loader.py", r"train_end = int\(len\(X\) \* ([\d.]+)\)"))

    train_rows = int(len(bike_df) * train_part)
    batches = -(-train_rows // batch)
    hidden_weights = inputs * hidden + hidden
    output_weights = hidden + 1

    return {
        "inputs": inputs,
        "features": ", ".join(features),
        "hidden": hidden,
        "batch": batch,
        "epochs": epochs,
        "batches": batches,
        "passes": f"{batches * epochs:,}",
        "hidden_weights": hidden_weights,
        "output_weights": output_weights,
        "weights": hidden_weights + output_weights,
        "train_rows": f"{train_rows:,}",
        "trials": len(pd.read_csv(TRIALS_PATH))
    }


# Questions that sir gave us in class, with other ways to ask them.
# The names in { } are filled with values from the project files.
CLASS_QUESTIONS = [
    {
        "topic": "Layers and neurons",
        "question": "What is the size of your input layer, and why?",
        "ask": "What must you change if I give you one more column?",
        "answer": "The input size is {inputs}, because of the number of features: {features}. Each feature needs one input. With one more feature it would be one bigger.",
        "file": "src/train.py",
        "code": "input_size=train_loader.dataset.X.shape[1]",
        "lines": 1
    },
    {
        "topic": "Layers and neurons",
        "question": "What is the size of your output, and what does it tell you?",
        "ask": "Why is there a 1 in your last layer?",
        "answer": "The output size is 1, because we predict one number: how many bikes are rented in that hour. This is regression. The number is scaled first, and `inverse_transform` changes it back to bikes.",
        "file": "src/model.py",
        "code": "nn.Linear(hidden_size, 1)",
        "lines": 1
    },
    {
        "topic": "Layers and neurons",
        "question": "What are your hidden layers?",
        "ask": "How deep is your network?",
        "answer": "There is one hidden layer with {hidden} neurons, between the input and the output. It learns patterns, for example how hour and weather work together.",
        "file": "src/model.py",
        "code": "self.network = nn.Sequential(",
        "lines": 5
    },
    {
        "topic": "Layers and neurons",
        "question": "Why {hidden} neurons?",
        "ask": "Who decided this number, you or the computer?",
        "answer": "Optuna tried 16, 32, 48 and 64. The trial with the lowest validation RMSE used {hidden}. The default in `model.py` is 48, but the final model uses the value from Optuna.",
        "file": "src/tune.py",
        "code": "hidden_size = trial.",
        "lines": 4
    },
    {
        "topic": "Layers and neurons",
        "question": "What does each neuron do?",
        "ask": "Show me the calculation of one neuron.",
        "answer": "It multiplies every input by a weight, adds the results, and adds a bias. In the hidden layer ReLU comes next. One hidden neuron has {inputs} weights and 1 bias.",
        "file": "src/model.py",
        "code": "nn.Linear(input_size, hidden_size)",
        "lines": 2
    },
    {
        "topic": "Layers and neurons",
        "question": "Where did you use neurons, and for what?",
        "ask": "How many neurons are in your project?",
        "answer": "{hidden} neurons in the hidden layer find patterns. 1 neuron in the output layer joins them into one prediction. The input layer does no calculation, it only passes the {inputs} values on.",
        "file": "src/model.py",
        "code": "nn.Linear(input_size, hidden_size)",
        "lines": 3
    },
    {
        "topic": "Layers and neurons",
        "question": "How many weights and biases does the model have?",
        "ask": "Why do you get this number of parameters?",
        "answer": "{inputs} x {hidden} + {hidden} = {hidden_weights} in the hidden layer, and {hidden} + 1 = {output_weights} in the output layer. Together {weights}.",
        "file": "src/model.py",
        "code": "total = sum(",
        "lines": 2
    },
    {
        "topic": "Layers and neurons",
        "question": "Batch size is {batch} and hidden size is {hidden}. Is it the same thing?",
        "ask": "What does the first number in the shape [{batch}, {inputs}] mean?",
        "answer": "No. Batch size is how many records go in together. Hidden size is how many neurons the hidden layer has. In `[{batch}, {inputs}]` the first number is records and the second is features.",
        "file": "src/train.py",
        "code": "BATCH_SIZE =",
        "lines": 1
    },
    {
        "topic": "Activation function",
        "question": "Which activation function did you use, and why?",
        "ask": "What if I delete the ReLU line?",
        "answer": "ReLU, after the hidden layer. It changes negative values to 0 and keeps positive values. Without it, two Linear layers together are the same as one straight line, so the model could not learn curves.",
        "file": "src/model.py",
        "code": "nn.ReLU(),",
        "lines": 1
    },
    {
        "topic": "Activation function",
        "question": "How many activation functions are in one layer?",
        "ask": "Does every neuron have its own activation function?",
        "answer": "One activation function for the hidden layer: ReLU. It is applied to each of the {hidden} neuron outputs. The output layer has none.",
        "file": "src/model.py",
        "code": "self.network = nn.Sequential(",
        "lines": 5
    },
    {
        "topic": "Activation function",
        "question": "Why is there no activation function at the output?",
        "ask": "Why not Sigmoid at the end?",
        "answer": "We predict a number that can have any size. Sigmoid would keep it between 0 and 1, and ReLU would remove negative scaled values.",
        "file": "src/model.py",
        "code": "nn.Linear(hidden_size, 1)",
        "lines": 1
    },
    {
        "topic": "Forward and backward pass",
        "question": "Where did you use the forward pass, and what does it do?",
        "ask": "When does your model make a prediction in training?",
        "answer": "In `model(features)`. The data goes from the input through the hidden layer to the output and gives a prediction. PyTorch calls our `forward` function.",
        "file": "src/train.py",
        "code": "predictions = model(features)                  # 1. forward",
        "lines": 1
    },
    {
        "topic": "Forward and backward pass",
        "question": "Where did you use the backward pass, and what does it do?",
        "ask": "How does the model know which weight was wrong?",
        "answer": "In `loss.backward()`. It goes back from the loss and works out a gradient for every weight. A gradient shows how the loss changes when this weight changes.",
        "file": "src/train.py",
        "code": "loss.backward()                                # 4. new gradients",
        "lines": 1
    },
    {
        "topic": "Forward and backward pass",
        "question": "How many passes are there, and which one do you use where?",
        "ask": "Does the model go backward when you test it?",
        "answer": "Two. Training uses forward and backward for every batch. Validation, testing and prediction use only forward, because the model must not learn there.",
        "file": "src/train.py",
        "code": "for features, target in train_loader:",
        "lines": 9
    },
    {
        "topic": "Forward and backward pass",
        "question": "How many times do the passes run?",
        "ask": "How often are your weights updated?",
        "answer": "{batches} batches x {epochs} epochs = {passes} times for the final training. The weights change once for each batch.",
        "file": "src/train.py",
        "code": "EPOCHS =",
        "lines": 2
    },
    {
        "topic": "Forward and backward pass",
        "question": "Does backward() change the weights?",
        "ask": "Which line really teaches the model?",
        "answer": "No. `backward()` only finds the gradients. `optimizer.step()` changes the weights, and the learning rate sets how big the change is.",
        "file": "src/train.py",
        "code": "optimizer.zero_grad()                          # 3. clear old gradients",
        "lines": 3
    },
    {
        "topic": "Forward and backward pass",
        "question": "What happens if you remove loss.backward()?",
        "ask": "Can the model learn with the forward pass only?",
        "answer": "There are no new gradients, so `step()` has nothing to use. The weights stay the same and the model does not learn.",
        "file": "src/train.py",
        "code": "loss.backward()                                # 4. new gradients",
        "lines": 2
    },
    {
        "topic": "Error and loss function",
        "question": "Where do you compare the output with the real value?",
        "ask": "Which line finds the error?",
        "answer": "In `loss_function(predictions, target)`. It comes after the forward pass and before the backward pass. `target` is the real value.",
        "file": "src/train.py",
        "code": "loss = loss_function(predictions, target)      # 2. loss",
        "lines": 1
    },
    {
        "topic": "Error and loss function",
        "question": "Which loss function did you use, and why?",
        "ask": "How does your code punish a big mistake?",
        "answer": "`nn.MSELoss`: the average of (prediction - target) squared. We predict a number, and the square makes big mistakes count much more.",
        "file": "src/train.py",
        "code": "loss_function = nn.MSELoss()",
        "lines": 1
    },
    {
        "topic": "Error and loss function",
        "question": "Why not CrossEntropyLoss?",
        "ask": "Can I use the loss of a classification project here?",
        "answer": "CrossEntropyLoss is for classes. Our answer is a number. `L1Loss` would also be possible, but it punishes big mistakes less.",
        "file": "src/train.py",
        "code": "loss_function = nn.MSELoss()",
        "lines": 1
    },
    {
        "topic": "Error and loss function",
        "question": "What is the difference between loss and RMSE or MAE?",
        "ask": "Why is your loss below 1 but your error is many bikes?",
        "answer": "The loss is used for learning, on scaled values. MAE and RMSE are for people: we change the values back to bikes first and then calculate them.",
        "file": "src/train.py",
        "code": "# Convert scaled values back into rental counts",
        "lines": 5
    },
    {
        "topic": "Error and loss function",
        "question": "Where is the error compared for the final result?",
        "ask": "Which file tells me if the model is good?",
        "answer": "`evaluate_model` compares real and predicted bikes and gives MAE, RMSE and R². It does not train the model.",
        "file": "src/evaluate.py",
        "code": "mae = mean_absolute_error(",
        "lines": 3
    },
    {
        "topic": "torch.no_grad()",
        "question": "What is the purpose of torch.no_grad(), and where did you use it?",
        "ask": "What is different in your validation code?",
        "answer": "It tells PyTorch not to keep data for gradients. This saves memory and time. We use it in validation, testing and prediction, where there is no backward pass.",
        "file": "src/train.py",
        "code": "with torch.no_grad():",
        "lines": 5
    },
    {
        "topic": "torch.no_grad()",
        "question": "What happens if you put no_grad() around the training?",
        "ask": "Why is it not in train_one_epoch?",
        "answer": "`loss.backward()` gives an error, because PyTorch kept nothing to calculate gradients from. So the model cannot learn.",
        "file": "src/train.py",
        "code": "def train_one_epoch",
        "lines": 12
    },
    {
        "topic": "torch.no_grad()",
        "question": "Are no_grad() and eval() the same?",
        "ask": "If you write eval(), do you still need no_grad()?",
        "answer": "No. `eval()` switches layers like Dropout to test mode. `no_grad()` stops the gradient work. We use both. BikeWise has no Dropout, so here `eval()` is only the correct habit.",
        "file": "src/train.py",
        "code": "def validate",
        "lines": 7
    },
    {
        "topic": "CPU or GPU",
        "question": "Where did you train the model, on CPU or GPU?",
        "ask": "Which part of your laptop did the work?",
        "answer": "On the CPU. The code never moves the model or the data to a GPU, and PyTorch uses the CPU by default.",
        "file": "src/train.py",
        "code": "model = BikeDemandModel(",
        "lines": 4
    },
    {
        "topic": "CPU or GPU",
        "question": "Why did you use the CPU?",
        "ask": "Would a GPU make your project better?",
        "answer": "The model is small: {weights} weights and {train_rows} training records. The whole search with {trials} trials took about 10 minutes. A GPU can be faster for big models, but it does not make this model more accurate.",
        "file": "src/train.py",
        "code": "BATCH_SIZE =",
        "lines": 1
    },
    {
        "topic": "CPU or GPU",
        "question": "How would you train on a GPU?",
        "ask": "What must change in the code for a GPU?",
        "answer": "Nothing. `device` is chosen once in `src/model.py`: `cuda` if there is a GPU, else `cpu`. The other files import it and use `.to(device)` on the model and on every batch. Only PyTorch with GPU support must be installed.",
        "file": "src/model.py",
        "code": "device = ",
        "lines": 1
    },
    {
        "topic": "CPU or GPU",
        "question": "What does map_location=\"cpu\" mean?",
        "ask": "Can I open your model on a laptop without a GPU?",
        "answer": "Yes. It loads the saved weights on the CPU, also if they were saved on a GPU.",
        "file": "src/test_evaluation.py",
        "code": "torch.load(model_path, map_location=\"cpu\")",
        "lines": 1
    },
    {
        "topic": "CPU or GPU",
        "question": "Is Databricks training your model?",
        "ask": "What does the cloud do in your project?",
        "answer": "No. The training runs on our laptop. Databricks MLflow only stores the settings, scores, files and the model.",
        "file": "src/train.py",
        "code": "mlflow.set_tracking_uri(\"databricks\")",
        "lines": 1
    }
]


def show_class_questions():

    values = get_values()
    topics = list(dict.fromkeys(item["topic"] for item in CLASS_QUESTIONS))

    left, right = st.columns([2, 1], vertical_alignment="bottom")
    topic = left.selectbox("Topic", topics, key="class_topic")
    practice = right.toggle("Hide the answers", key="class_practice")

    st.write("Sir may ask these in an indirect way. The second question shows how.")

    for item in CLASS_QUESTIONS:

        if item["topic"] != topic:
            continue

        with st.expander(item["question"].format(**values)):

            st.markdown(f"**He can also ask:** {item['ask'].format(**values)}")

            line, code = get_code(item["file"], item["code"], item["lines"])
            place = item["file"]

            if not place.endswith(".ipynb"):
                place += f", line {line}"

            st.caption(place)
            st.code(code, language="python", wrap_lines=True)

            if practice:
                st.write("Answer aloud, then show the answers.")
            else:
                st.markdown(item["answer"].format(**values))
