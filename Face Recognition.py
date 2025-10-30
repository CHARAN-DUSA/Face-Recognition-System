import tkinter as tk
from tkinter import ttk, messagebox as mess
import tkinter.simpledialog as tsd
import cv2, os, csv, numpy as np
from PIL import Image
import pandas as pd
import datetime, time

# -------------------------- UTILITY FUNCTIONS --------------------------
def assure_path_exists(path):
    if not os.path.exists(path):
        os.makedirs(path)

def tick():
    time_string = time.strftime('%H:%M:%S')
    clock.config(text=time_string)
    clock.after(200, tick)

def check_haarcascadefile():
    if not os.path.isfile("haarcascade_frontalface_default.xml"):
        mess.showerror("File Missing", "Haarcascade XML not found! Contact support.")
        window.destroy()

def contact():
    mess.showinfo("Contact Us", "Please contact: 'xxxxxxxxxxxxx@gmail.com'")

# -------------------------- PASSWORD FUNCTIONS --------------------------
def save_pass():
    psd_file = r"TrainingImageLabel\psd.txt"
    if os.path.isfile(psd_file):
        with open(psd_file, "r") as tf:
            key = tf.read()
    else:
        master.destroy()
        new_pas = tsd.askstring('Set Password', 'Enter a new password:', show='*')
        if new_pas:
            assure_path_exists("TrainingImageLabel/")
            with open(psd_file, "w") as tf:
                tf.write(new_pas)
            mess.showinfo("Success", "Password set successfully!")
        return

    op, newp, nnewp = old.get(), new.get(), nnew.get()
    if op != key:
        mess.showerror("Error", "Old password incorrect!")
        return
    if newp != nnewp:
        mess.showerror("Error", "Confirm new password again!")
        return
    with open(psd_file, "w") as tf:
        tf.write(newp)
    mess.showinfo("Success", "Password changed successfully!")
    master.destroy()

def change_pass():
    global master, old, new, nnew
    master = tk.Toplevel()
    master.geometry("400x160")
    master.title("Change Password")
    master.resizable(False, False)
    master.configure(bg="white")

    tk.Label(master, text="Old Password", bg='white').place(x=10, y=10)
    old = tk.Entry(master, width=25, show='*')
    old.place(x=180, y=10)

    tk.Label(master, text="New Password", bg='white').place(x=10, y=45)
    new = tk.Entry(master, width=25, show='*')
    new.place(x=180, y=45)

    tk.Label(master, text="Confirm New Password", bg='white').place(x=10, y=80)
    nnew = tk.Entry(master, width=25, show='*')
    nnew.place(x=180, y=80)

    tk.Button(master, text="Save", command=save_pass, bg="#3ece48").place(x=10, y=120)
    tk.Button(master, text="Cancel", command=master.destroy, bg="red").place(x=200, y=120)

def psw():
    psd_file = r"TrainingImageLabel\psd.txt"
    if not os.path.isfile(psd_file):
        new_pas = tsd.askstring('Set Password', 'Enter a new password:', show='*')
        if new_pas:
            assure_path_exists("TrainingImageLabel/")
            with open(psd_file, "w") as tf:
                tf.write(new_pas)
            mess.showinfo("Success", "Password set successfully!")
        return
    with open(psd_file, "r") as tf:
        key = tf.read()
    password = tsd.askstring('Password', 'Enter password:', show='*')
    if password == key:
        TakeImages()
    elif password:
        mess.showerror("Error", "Wrong password!")

# -------------------------- CLEAR INPUTS --------------------------
def clear(): txt.delete(0, 'end'); message1.config(text="1) Take Images >>> 2) Save Profile")
def clear2(): txt2.delete(0, 'end'); message1.config(text="1) Take Images >>> 2) Save Profile")

# -------------------------- FACE RECOGNITION --------------------------
def TakeImages():
    check_haarcascadefile()
    assure_path_exists("StudentDetails/")
    assure_path_exists("TrainingImage/")

    student_file = r"StudentDetails\StudentDetails.csv"
    columns = ['SERIAL NO.', '', 'ID', '', 'NAME']
    serial = 1
    if os.path.isfile(student_file):
        with open(student_file, 'r') as f:
            serial = sum(1 for _ in f) // 2 + 1
    else:
        with open(student_file, 'a+', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(columns)

    Id, name = txt.get(), txt2.get()
    if not name.replace(" ", "").isalpha():
        message.config(text="Enter correct name")
        return

    cam = cv2.VideoCapture(0)
    detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    sampleNum = 0
    while True:
        ret, img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)
        for (x,y,w,h) in faces:
            sampleNum += 1
            cv2.rectangle(img, (x,y),(x+w,y+h),(255,0,0),2)
            cv2.imwrite(fr"TrainingImage/{name}.{serial}.{Id}.{sampleNum}.jpg", gray[y:y+h, x:x+w])
        cv2.imshow("Taking Images", img)
        if cv2.waitKey(100) & 0xFF == ord('q'): break
        elif sampleNum > 100: break
    cam.release()
    cv2.destroyAllWindows()

    row = [serial, '', Id, '', name]
    with open(student_file, 'a+', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(row)
    message1.config(text=f"Images taken for ID: {Id}")

def getImagesAndLabels(path):
    faces, Ids = [], []
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    for imagePath in imagePaths:
        pilImage = Image.open(imagePath).convert('L')
        imageNp = np.array(pilImage, 'uint8')
        ID = int(os.path.split(imagePath)[-1].split(".")[1])
        faces.append(imageNp)
        Ids.append(ID)
    return faces, Ids

def TrainImages():
    check_haarcascadefile()
    assure_path_exists("TrainingImageLabel/")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, Ids = getImagesAndLabels("TrainingImage/")
    if len(faces) == 0:
        mess.showerror("Error", "No registrations found!")
        return
    recognizer.train(faces, np.array(Ids))
    recognizer.save(r"TrainingImageLabel\Trainner.yml")
    message1.config(text="Profile Saved Successfully")
    message.config(text=f"Total Registrations: {len(Ids)}")

def TrackImages():
    check_haarcascadefile()
    assure_path_exists("Attendance/")
    assure_path_exists("StudentDetails/")

    for k in tv.get_children(): tv.delete(k)

    train_file = r"TrainingImageLabel\Trainner.yml"
    if not os.path.isfile(train_file):
        mess.showerror("Error", "Trainner file missing! Save profile first.")
        return
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(train_file)

    student_file = r"StudentDetails\StudentDetails.csv"
    if not os.path.isfile(student_file):
        mess.showerror("Error", "Student details missing!")
        return
    df = pd.read_csv(student_file)

    cam = cv2.VideoCapture(0)
    faceCascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    font = cv2.FONT_HERSHEY_SIMPLEX
    ts = time.time()
    date = datetime.datetime.fromtimestamp(ts).strftime('%d-%m-%Y')
    col_names = ['Id', '', 'Name', '', 'Date', '', 'Time']
    attendance = []

    while True:
        ret, im = cam.read()
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, 1.2, 5)
        for (x,y,w,h) in faces:
            serial, conf = recognizer.predict(gray[y:y+h, x:x+w])
            if conf < 50:
                ts = time.time()
                date = datetime.datetime.fromtimestamp(ts).strftime('%d-%m-%Y')
                timeStamp = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
                aa = df.loc[df['SERIAL NO.'] == serial]['NAME'].values
                ID_val = df.loc[df['SERIAL NO.'] == serial]['ID'].values
                aa_str = str(aa[0]) if len(aa) > 0 else 'Unknown'
                ID_str = str(ID_val[0]) if len(ID_val) > 0 else 'Unknown'
                attendance.append([ID_str, '', aa_str, '', date, '', timeStamp])
                cv2.putText(im, aa_str, (x, y+h), font, 1, (255,255,255), 2)
            else:
                cv2.putText(im, "Unknown", (x, y+h), font, 1, (255,255,255), 2)
        cv2.imshow('Attendance', im)
        if cv2.waitKey(1) == ord('q'): break

    cam.release()
    cv2.destroyAllWindows()

    att_file = fr"Attendance\Attendance_{date}.csv"
    if not os.path.isfile(att_file):
        with open(att_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(col_names)
    with open(att_file, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(attendance)

    for line in attendance:
        tv.insert('', 0, text=line[0], values=(line[2], line[4], line[6]))

# -------------------------- GUI --------------------------
window = tk.Tk()
window.title("Face Recognition Attendance System")
window.geometry("1200x720")
window.configure(bg="#262523")

# Clock
clock = tk.Label(window, fg="orange", bg="#262523", font=('times', 22, 'bold'))
clock.place(x=1000, y=10)
tick()

# Frames
frame1 = tk.Frame(window, bg="#00aeff")
frame1.place(relx=0.05, rely=0.15, relwidth=0.4, relheight=0.8)
frame2 = tk.Frame(window, bg="#00aeff")
frame2.place(relx=0.5, rely=0.15, relwidth=0.45, relheight=0.8)

# Labels & Entries
tk.Label(frame2, text="Enter ID", bg="#00aeff").place(x=30, y=30)
txt = tk.Entry(frame2, width=30)
txt.place(x=150, y=30)

tk.Label(frame2, text="Enter Name", bg="#00aeff").place(x=30, y=70)
txt2 = tk.Entry(frame2, width=30)
txt2.place(x=150, y=70)

message1 = tk.Label(frame2, text="1) Take Images >>> 2) Save Profile", bg="#00aeff")
message1.place(x=30, y=110)
message = tk.Label(frame2, text="", bg="#00aeff")
message.place(x=30, y=140)

# Buttons
tk.Button(frame2, text="Clear", command=clear, bg="red").place(x=150, y=170)
tk.Button(frame2, text="Take Images", command=psw, bg="green").place(x=30, y=170)
tk.Button(frame2, text="Train Images", command=TrainImages, bg="orange").place(x=270, y=170)
tk.Button(frame2, text="Track Images", command=TrackImages, bg="blue").place(x=30, y=210)
tk.Button(frame2, text="Change Password", command=change_pass, bg="purple").place(x=270, y=210)
tk.Button(frame2, text="Contact", command=contact, bg="gray").place(x=150, y=210)

# Treeview for Attendance
tv = ttk.Treeview(frame1, columns=("Name", "Date", "Time"))
tv.heading("#0", text="ID")
tv.heading("Name", text="Name")
tv.heading("Date", text="Date")
tv.heading("Time", text="Time")
tv.place(relwidth=1, relheight=1)

window.mainloop()
