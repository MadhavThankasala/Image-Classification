import torch
from torchvision import transforms
from PIL import Image
from model import Net

classes = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')

# load model
model = Net()
model.load_state_dict(torch.load("model.pth", map_location=torch.device('cpu')))
model.eval()

transform = transforms.Compose([
    transforms.Resize((32,32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))
])

def predict_image(image_bytes):
    img = Image.open(image_bytes).convert('RGB')
    img_t = transform(img).unsqueeze(0)
    outputs = model(img_t)
    _, predicted = torch.max(outputs, 1)
    return classes[predicted.item()]
