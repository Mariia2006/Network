using Microsoft.VisualBasic;
using Microsoft.Win32;
using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Data;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Navigation;
using System.Windows.Shapes;
using Accord.Neuro;
using Accord.Neuro.Learning;
using System.Runtime.InteropServices;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;

namespace WpfApp4
{
    public partial class MainWindow : Window
    {
        private readonly string _trainingDataPath = @"C:\Users\marym\OneDrive\Робочий стіл\WpfApp4\WpfApp4\bin\Debug\net8.0-windows\Weather";

        private ActivationNetwork _network;
        private List<string> _classLabels;

        private string _currentFilePath;

        private const int ImageSize = 32;
        private const int NumInputs = ImageSize * ImageSize * 3;

        public MainWindow()
        {
            InitializeComponent();
        }

        private void Window_Loaded(object sender, RoutedEventArgs e)
        {
            TxtStatus.Text = "Статус: Готовий до навчання...";
            BtnLoadImage.IsEnabled = false;
            BtnTrainModel.IsEnabled = true;

            if (!Directory.Exists(_trainingDataPath))
            {
                TxtStatus.Text = "Статус: Помилка!";
                MessageBox.Show($"Папку для навчання не знайдено: {_trainingDataPath}\n" +
                                "Будь ласка, створіть її та додайте підпапки з фото.",
                                "Помилка", MessageBoxButton.OK, MessageBoxImage.Error);
                BtnTrainModel.IsEnabled = false;
            }
        }

        private async void BtnTrainModel_Click(object sender, RoutedEventArgs e)
        {
            BtnTrainModel.IsEnabled = false;
            BtnLoadImage.IsEnabled = false;
            TxtStatus.Text = "Статус: Навчання... (Backpropagation)";

            try
            {
                string result = await Task.Run(() => TrainModelLogic());
                TxtStatus.Text = $"Статус: {result}";
                BtnLoadImage.IsEnabled = true;
            }
            catch (Exception ex)
            {
                TxtStatus.Text = "Статус: Помилка навчання!";
                MessageBox.Show($"Помилка: {ex.Message}", "Помилка", MessageBoxButton.OK, MessageBoxImage.Error);
            }
            finally
            {
                BtnTrainModel.IsEnabled = true;
            }
        }

        private string TrainModelLogic()
        {
            var inputsList = new List<double[]>();
            var outputsList = new List<int>();
            _classLabels = new List<string>();

            var directories = Directory.GetDirectories(_trainingDataPath);

            foreach (var dir in directories)
            {
                string label = new DirectoryInfo(dir).Name;
                if (!_classLabels.Contains(label))
                {
                    _classLabels.Add(label);
                }
                int classIndex = _classLabels.IndexOf(label);

                var files = Directory.GetFiles(dir, "*.*")
                    .Where(f => f.EndsWith(".jpg", StringComparison.OrdinalIgnoreCase) ||
                                f.EndsWith(".jpeg", StringComparison.OrdinalIgnoreCase) ||
                                f.EndsWith(".png", StringComparison.OrdinalIgnoreCase) ||
                                f.EndsWith(".bmp", StringComparison.OrdinalIgnoreCase));

                foreach (var file in files)
                {
                    inputsList.Add(ExtractFeatures(file));
                    outputsList.Add(classIndex);
                }
            }

            if (inputsList.Count == 0) throw new Exception("Тренувальних фото не знайдено.");

            if (_classLabels.Count < 2) throw new Exception("Потрібно як мінімум 2 класи (папки) для навчання.");

            double[][] inputs = inputsList.ToArray();

            int numClasses = _classLabels.Count;
            double[][] outputs = new double[inputs.Length][];
            for (int i = 0; i < inputs.Length; i++)
            {
                outputs[i] = new double[numClasses];
                outputs[i][outputsList[i]] = 1.0;
            }

            int hiddenNeurons = 100;
            _network = new ActivationNetwork(
                new SigmoidFunction(),
                NumInputs,    
                hiddenNeurons,   
                numClasses       
            );
            new NguyenWidrow(_network).Randomize();

            var teacher = new BackPropagationLearning(_network)
            {
                LearningRate = 0.1,
                Momentum = 0.5
            };

            double error = 1.0;
            int epochs = 10000;
            for (int i = 0; i < epochs; i++)
            {
                error = teacher.RunEpoch(inputs, outputs) / inputs.Length;
                if (error < 0.001) 
                    break;
            }

            return $"Навчання завершено. Класів: {numClasses}. Помилка: {error:F4}";
        }

        private async void BtnLoadImage_Click(object sender, RoutedEventArgs e)
        {
            if (_network == null)
            {
                MessageBox.Show("Модель ще не навчена. Натисніть 'Навчити модель' спочатку.");
                return;
            }

            OpenFileDialog openFileDialog = new OpenFileDialog
            {
                Filter = "Зображення|*.jpg;*.jpeg;*.png;*.bmp",
                Title = "Оберіть фото погоди"
            };

            if (openFileDialog.ShowDialog() == true)
            {
                _currentFilePath = openFileDialog.FileName;

                BitmapImage bitmap = new BitmapImage();
                bitmap.BeginInit();
                bitmap.UriSource = new Uri(_currentFilePath);
                bitmap.EndInit();
                ImgDisplay.Source = bitmap;

                TxtStatus.Text = "Статус: Аналізую...";

                double[] features = await Task.Run(() => ExtractFeatures(_currentFilePath));
                double[] result = _network.Compute(features);

                var predictionsList = new List<(string Label, double Confidence)>();
                for (int i = 0; i < result.Length; i++)
                {
                    predictionsList.Add((_classLabels[i], result[i]));
                }

                var sortedPredictions = predictionsList.OrderByDescending(p => p.Confidence);

                var builder = new System.Text.StringBuilder();
                foreach (var pred in sortedPredictions)
                {
                    // Додаємо рядок, напр. "Summer: 80.5%"
                    builder.AppendLine($"{pred.Label}: {pred.Confidence:P1}");
                }

                TxtPrediction.Text = builder.ToString();

                TxtStatus.Text = "Статус: Аналіз завершено.";
                BtnTrainWrong.IsEnabled = true;
            }
        }

        private double[] ExtractFeatures(string imagePath)
        {
            BitmapImage bitmap = new BitmapImage();
            bitmap.BeginInit();
            bitmap.UriSource = new Uri(imagePath, UriKind.Absolute);
            bitmap.CacheOption = BitmapCacheOption.OnLoad;
            bitmap.EndInit();
            bitmap.Freeze();

            var resizedBitmap = new TransformedBitmap(bitmap,
                new ScaleTransform(
                    (double)ImageSize / bitmap.PixelWidth,
                    (double)ImageSize / bitmap.PixelHeight
                ));

            FormatConvertedBitmap convertedBitmap = new FormatConvertedBitmap(
                resizedBitmap, System.Windows.Media.PixelFormats.Bgr24, null, 0);

            int width = convertedBitmap.PixelWidth; 
            int height = convertedBitmap.PixelHeight; 
            int stride = width * 3; 
            byte[] pixels = new byte[height * stride]; 

            convertedBitmap.CopyPixels(pixels, stride, 0);

            double[] features = new double[pixels.Length];
            for (int i = 0; i < pixels.Length; i++)
            {
                features[i] = (double)pixels[i] / 255.0;
            }

            return features; 
        }

        private void BtnTrainWrong_Click(object sender, RoutedEventArgs e)
        {
            if (string.IsNullOrEmpty(_currentFilePath)) return;

            string correctLabel = Interaction.InputBox(
                "Це фото не розпізнано вірно. Яка тут погода насправді? \n(Введіть точну назву папки, напр. 'Сонячно' або 'Дощ')",
                "Допоможіть мені навчитися",
                "");

            if (string.IsNullOrWhiteSpace(correctLabel)) return;

            try
            {
                string destinationDir = System.IO.Path.Combine(_trainingDataPath, correctLabel);
                if (!Directory.Exists(destinationDir))
                {
                    Directory.CreateDirectory(destinationDir);
                }

                string fileName = System.IO.Path.GetFileName(_currentFilePath);
                string destFile = System.IO.Path.Combine(destinationDir, fileName);

                int count = 1;
                while (File.Exists(destFile))
                {
                    string ext = System.IO.Path.GetExtension(fileName);
                    string nameOnly = System.IO.Path.GetFileNameWithoutExtension(fileName);
                    destFile = System.IO.Path.Combine(destinationDir, $"{nameOnly}_{count++}{ext}");
                }

                File.Copy(_currentFilePath, destFile);

                MessageBox.Show($"Дякую! Фото збережено в папку '{correctLabel}'.\n\n" +
                                "**Не забудьте натиснути 'Навчити модель' знову**, " +
                                "щоб оновити модель з урахуванням цього фото!",
                                "Навчання", MessageBoxButton.OK, MessageBoxImage.Information);

                BtnTrainWrong.IsEnabled = false;
                ImgDisplay.Source = null;
                TxtPrediction.Text = "---";
            }
            catch (Exception ex)
            {
                MessageBox.Show($"Сталася помилка: {ex.Message}", "Помилка копіювання", MessageBoxButton.OK, MessageBoxImage.Error);
            }
        }
    }
}