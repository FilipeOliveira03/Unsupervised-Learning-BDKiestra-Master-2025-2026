from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def confusion_matrix_display(actual, predicted, component):
    cm = confusion_matrix(actual,predicted)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Growt', 'Growth'])

    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix', fontsize=15, pad=20)
    plt.xlabel('Prediction', fontsize=11)
    plt.ylabel('Actual', fontsize=11)
    plt.gca().xaxis.set_label_position('top')
    plt.gca().xaxis.tick_top()
    plt.gca().figure.subplots_adjust(bottom=0.2)
    plt.gca().figure.text(0.5, 0.05, 'Prediction', ha='center', fontsize=13)
    path_save = '/media/public_data/Projects/extern/BDKiestra/personal_folders/Project_2/filipe/results/plot_save/'
    plt.savefig(path_save + f"plot_confusion_matrix_save_{component}.png", dpi=300, bbox_inches='tight')
    plt.show()
