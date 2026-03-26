import tkinter as tk 
from PIL import ImageGrab , Image
import joblib 
import numpy as np

# loading the model 
model = joblib.load('svm_mnist_model.joblib')
scaler = joblib.load('mnist_scaler.joblib')

window = tk.Tk()

# creating the basic window 
window.geometry("840x600")
window.resizable(0,0)
window.title("Hand Digit Recognition ")
window.iconbitmap(default='icon1.ico')
window.config(bg="black")

# drawing on the window 

last_x ,last_y = None ,None 

def start_drawing(event):
    global last_x,last_y
    last_x,last_y = event.x,event.y 

def sketch(event):
    global last_x,last_y 
    if last_x and last_y: 
        canvas.create_line(
            last_x , last_y,event.x,event.y,
            width =24 , 
            fill="white",
            capstyle= tk.ROUND, 
            smooth=True, 
            splinesteps=36 

        )
        # update the last position to the current one 
        last_x , last_y = event.x,event.y

def stop_drawing(event):
    global last_x,last_y 
    last_x,last_y = None , None


def clear_canvas():
    canvas.delete("all")
    status_var.set("Draw a number...")

canvas = tk.Canvas(window,bg="black",width=840,height=555,cursor="pencil",bd=0,highlightthickness=0)
canvas.place(x=0,y=40)
canvas.bind("<Button-1>", start_drawing)     
canvas.bind("<B1-Motion>", sketch)           
canvas.bind("<ButtonRelease-1>", stop_drawing) 

# Capturing the screen of canvas 

def checkfunc():
    window.update() 

    #  Get exact canvas coordinates on the screen
    x = window.winfo_rootx() + canvas.winfo_x()
    y = window.winfo_rooty() + canvas.winfo_y()
    x1 = x + canvas.winfo_width()
    y1 = y + canvas.winfo_height()

    #  Grab the screen area
    screenshot = ImageGrab.grab(bbox=(x, y, x1, y1))
    img = screenshot.convert("L")
    img = img.point(lambda p: 255 if p > 100 else 0)
    img_resized = img.resize((20, 20), Image.Resampling.LANCZOS)
    final_img = Image.new("L", (28, 28), (0)) 
    final_img.paste(img_resized, (4, 4))      
    final_img.save("digit.png") 
    img_array = np.array(final_img)
    flattened_img = img_array.reshape(1, -1).astype(float)

    try:
        scaled_img = scaler.transform(flattened_img)
        prediction = model.predict(scaled_img)
        status_var.set(f"The Number is {prediction[0]}")
    except Exception as e:
        print(f"Prediction Error: {e}")
        status_var.set("Error!")


#  creating the header section 

frame = tk.Frame(window,bg="#253900",width=840,height=40)
frame.pack(padx=00,pady=00)

# Check button 
button = tk.Button(frame,text='Check ',command=checkfunc ,fg="#EEEEEE" ,width=30,height=2,background="#08CB00",cursor="hand2",relief="flat",bd=0,
                 font=("Arial", 10, "bold"),activebackground="#08CB00",        # Matches 'bg' so it doesn't turn white
    activeforeground="#EEEEEE"  )

button.place(x=1,y=1)

# new button 
button1 = tk.Button(frame,command=clear_canvas,text='New ' ,fg="#EEEEEE" ,width=30,height=2,background="#08CB00",cursor="hand2",relief="flat",bd=0,
                 font=("Arial", 10, "bold"),activebackground="#08CB00",        # Matches 'bg' so it doesn't turn white
    activeforeground="#EEEEEE" ,)

button1.place(x=592,y=1)

# Text window 

status_var = tk.StringVar(value="Draw a Number ")

display_label = tk.Label(
    frame, 
    textvariable=status_var, 
    font=("Helvetica", 24), 
    bg="#253900", 
    fg="white",
   
)

display_label.place(x=300,y=1)
window.mainloop()