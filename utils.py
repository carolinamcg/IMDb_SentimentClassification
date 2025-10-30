import json
import matplotlib.pyplot as plt

def save_data(data, filename, base_path='/content/drive/MyDrive/Anansi_00/Transformers_Seminar/Sequence_Classification/'):
  with open(base_path + filename +".txt", "w") as fp:
    json.dump(data, fp)
  print("Saved successfully!")

def load_data(filename, base_path='/content/drive/MyDrive/Anansi_00/Transformers_Seminar/Sequence_Classification/'):
  with open(base_path + filename +".txt", "r") as fp:
    data = json.load(fp)
  return data

def plot_history(history, n_epochs):
    for metric in ['Accuracy', 'Loss']:
      # summarize history for accuracy and loss
      legend = []
      for k in history.keys(): 
        if metric in k:
          plt.plot(history[k])
          legend.append(k)
      plt.title('model' + metric)
      plt.ylabel(metric)
      plt.xlabel('epoch')
      plt.legend(legend, loc='upper left')
      plt.show()

