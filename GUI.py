# GUI.py - Giao diện nhận dạng biển số xe

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import os

import DetectChars
import DetectPlates

class LicensePlateGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Nhận Dạng Biển Số Xe - PTIT")
        self.root.geometry("1200x700")
        self.root.configure(bg="#2c3e50")
        
        # Variables
        self.imgOriginal = None
        self.imgPath = None
        self.licPlate = None
        
        # Load KNN model
        self.knnLoaded = DetectChars.loadKNNDataAndTrainKNN()
        if not self.knnLoaded:
            messagebox.showerror("Lỗi", "Không thể load dữ liệu KNN!")
        
        self.setupUI()
    
    def setupUI(self):
        # Title
        titleFrame = tk.Frame(self.root, bg="#2c3e50")
        titleFrame.pack(pady=10)
        
        titleLabel = tk.Label(titleFrame, 
                              text="🚗 HỆ THỐNG NHẬN DẠNG BIỂN SỐ XE 🚗", 
                              font=("Arial", 20, "bold"),
                              fg="#ecf0f1", bg="#2c3e50")
        titleLabel.pack()
        
        subtitleLabel = tk.Label(titleFrame, 
                                 text="Đồ án Xử lý ảnh - Học viện Công nghệ Bưu chính Viễn thông",
                                 font=("Arial", 11),
                                 fg="#bdc3c7", bg="#2c3e50")
        subtitleLabel.pack()
        
        # Main content frame
        mainFrame = tk.Frame(self.root, bg="#2c3e50")
        mainFrame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Left panel - Original image
        leftPanel = tk.LabelFrame(mainFrame, text="Ảnh gốc", 
                                  font=("Arial", 12, "bold"),
                                  fg="#ecf0f1", bg="#34495e",
                                  width=500, height=450)
        leftPanel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        leftPanel.pack_propagate(False)
        
        self.originalImageLabel = tk.Label(leftPanel, bg="#34495e", 
                                           text="Chưa chọn ảnh",
                                           fg="#95a5a6", font=("Arial", 14))
        self.originalImageLabel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Right panel - Results
        rightPanel = tk.Frame(mainFrame, bg="#2c3e50", width=400)
        rightPanel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        # Plate image frame
        plateFrame = tk.LabelFrame(rightPanel, text="Biển số được phát hiện",
                                   font=("Arial", 12, "bold"),
                                   fg="#ecf0f1", bg="#34495e",
                                   height=150)
        plateFrame.pack(fill=tk.X, pady=5)
        plateFrame.pack_propagate(False)
        
        self.plateImageLabel = tk.Label(plateFrame, bg="#34495e",
                                        text="Chưa phát hiện",
                                        fg="#95a5a6", font=("Arial", 12))
        self.plateImageLabel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Threshold image frame
        threshFrame = tk.LabelFrame(rightPanel, text="Ảnh xử lý (Threshold)",
                                    font=("Arial", 12, "bold"),
                                    fg="#ecf0f1", bg="#34495e",
                                    height=150)
        threshFrame.pack(fill=tk.X, pady=5)
        threshFrame.pack_propagate(False)
        
        self.threshImageLabel = tk.Label(threshFrame, bg="#34495e",
                                         text="Chưa xử lý",
                                         fg="#95a5a6", font=("Arial", 12))
        self.threshImageLabel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Result frame
        resultFrame = tk.LabelFrame(rightPanel, text="Kết quả nhận dạng",
                                    font=("Arial", 12, "bold"),
                                    fg="#ecf0f1", bg="#34495e",
                                    height=120)
        resultFrame.pack(fill=tk.X, pady=5)
        resultFrame.pack_propagate(False)
        
        self.resultLabel = tk.Label(resultFrame, 
                                    text="---",
                                    font=("Arial", 28, "bold"),
                                    fg="#2ecc71", bg="#34495e")
        self.resultLabel.pack(fill=tk.BOTH, expand=True)
        
        # Buttons frame
        buttonFrame = tk.Frame(self.root, bg="#2c3e50")
        buttonFrame.pack(pady=15)
        
        # Style for buttons
        style = ttk.Style()
        style.configure("Custom.TButton", font=("Arial", 12), padding=10)
        
        # Select image button
        selectBtn = tk.Button(buttonFrame, text="📂 Chọn Ảnh", 
                              command=self.selectImage,
                              font=("Arial", 12, "bold"),
                              bg="#3498db", fg="white",
                              activebackground="#2980b9",
                              width=15, height=2,
                              cursor="hand2")
        selectBtn.pack(side=tk.LEFT, padx=10)
        
        # Detect button
        detectBtn = tk.Button(buttonFrame, text="🔍 Nhận Dạng",
                              command=self.detectPlate,
                              font=("Arial", 12, "bold"),
                              bg="#27ae60", fg="white",
                              activebackground="#1e8449",
                              width=15, height=2,
                              cursor="hand2")
        detectBtn.pack(side=tk.LEFT, padx=10)
        
        # Clear button
        clearBtn = tk.Button(buttonFrame, text="🗑️ Xóa",
                             command=self.clearAll,
                             font=("Arial", 12, "bold"),
                             bg="#e74c3c", fg="white",
                             activebackground="#c0392b",
                             width=15, height=2,
                             cursor="hand2")
        clearBtn.pack(side=tk.LEFT, padx=10)
        
        # Status bar
        self.statusVar = tk.StringVar()
        self.statusVar.set("Sẵn sàng")
        statusBar = tk.Label(self.root, textvariable=self.statusVar,
                             font=("Arial", 10),
                             fg="#bdc3c7", bg="#1a252f",
                             anchor=tk.W, padx=10)
        statusBar.pack(fill=tk.X, side=tk.BOTTOM)
    
    def selectImage(self):
        """Chọn ảnh từ máy tính"""
        filetypes = [
            ("Image files", "*.jpg *.jpeg *.png *.bmp"),
            ("All files", "*.*")
        ]
        
        initialDir = os.path.join(os.path.dirname(__file__), "LicPlateImages")
        
        self.imgPath = filedialog.askopenfilename(
            title="Chọn ảnh biển số xe",
            filetypes=filetypes,
            initialdir=initialDir
        )
        
        if self.imgPath:
            self.imgOriginal = cv2.imread(self.imgPath)
            
            if self.imgOriginal is None:
                messagebox.showerror("Lỗi", "Không thể đọc ảnh!")
                return
            
            self.displayImage(self.imgOriginal, self.originalImageLabel, maxSize=(480, 400))
            self.statusVar.set(f"Đã chọn: {os.path.basename(self.imgPath)}")
            
            # Clear previous results
            self.plateImageLabel.config(image="", text="Chưa phát hiện")
            self.threshImageLabel.config(image="", text="Chưa xử lý")
            self.resultLabel.config(text="---", fg="#2ecc71")
    
    def displayImage(self, cvImage, label, maxSize=(400, 300)):
        """Hiển thị ảnh OpenCV lên label Tkinter"""
        # Convert BGR to RGB
        if len(cvImage.shape) == 3:
            imgRGB = cv2.cvtColor(cvImage, cv2.COLOR_BGR2RGB)
        else:
            imgRGB = cv2.cvtColor(cvImage, cv2.COLOR_GRAY2RGB)
        
        # Resize to fit
        h, w = imgRGB.shape[:2]
        maxW, maxH = maxSize
        
        scale = min(maxW/w, maxH/h)
        if scale < 1:
            newW = int(w * scale)
            newH = int(h * scale)
            imgRGB = cv2.resize(imgRGB, (newW, newH))
        
        # Convert to PIL Image
        imgPIL = Image.fromarray(imgRGB)
        imgTk = ImageTk.PhotoImage(imgPIL)
        
        label.config(image=imgTk, text="")
        label.image = imgTk  # Keep reference
    
    def detectPlate(self):
        """Phát hiện và nhận dạng biển số"""
        if self.imgOriginal is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return
        
        if not self.knnLoaded:
            messagebox.showerror("Lỗi", "KNN model chưa được load!")
            return
        
        self.statusVar.set("Đang xử lý...")
        self.root.update()
        
        try:
            # Detect plates
            listOfPossiblePlates = DetectPlates.detectPlatesInScene(self.imgOriginal)
            
            # Detect chars in plates
            listOfPossiblePlates = DetectChars.detectCharsInPlates(listOfPossiblePlates)
            
            if len(listOfPossiblePlates) == 0:
                self.resultLabel.config(text="Không tìm thấy!", fg="#e74c3c")
                self.statusVar.set("Không phát hiện được biển số")
                messagebox.showinfo("Thông báo", "Không tìm thấy biển số xe trong ảnh!")
                return
            
            # Sort by number of chars (descending)
            listOfPossiblePlates.sort(key=lambda x: len(x.strChars), reverse=True)
            
            # Get the best plate
            self.licPlate = listOfPossiblePlates[0]
            
            if len(self.licPlate.strChars) == 0:
                self.resultLabel.config(text="Không đọc được!", fg="#e74c3c")
                self.statusVar.set("Phát hiện biển số nhưng không đọc được ký tự")
                return
            
            # Display plate image
            if self.licPlate.imgPlate is not None:
                self.displayImage(self.licPlate.imgPlate, self.plateImageLabel, maxSize=(350, 120))
            
            # Display threshold image
            if self.licPlate.imgThresh is not None:
                self.displayImage(self.licPlate.imgThresh, self.threshImageLabel, maxSize=(350, 120))
            
            # Display result
            plateText = self.licPlate.strChars
            self.resultLabel.config(text=plateText, fg="#2ecc71")
            
            # Draw rectangle on original image
            imgWithRect = self.imgOriginal.copy()
            self.drawRectangleAroundPlate(imgWithRect, self.licPlate)
            self.displayImage(imgWithRect, self.originalImageLabel, maxSize=(480, 400))
            
            self.statusVar.set(f"Nhận dạng thành công: {plateText}")
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Lỗi khi xử lý: {str(e)}")
            self.statusVar.set("Lỗi xử lý")
    
    def drawRectangleAroundPlate(self, imgOriginalScene, licPlate):
        """Vẽ khung quanh biển số"""
        p2fRectPoints = cv2.boxPoints(licPlate.rrLocationOfPlateInScene)
        p2fRectPoints = p2fRectPoints.astype(int)
        
        cv2.line(imgOriginalScene, tuple(p2fRectPoints[0]), tuple(p2fRectPoints[1]), (0, 255, 0), 3)
        cv2.line(imgOriginalScene, tuple(p2fRectPoints[1]), tuple(p2fRectPoints[2]), (0, 255, 0), 3)
        cv2.line(imgOriginalScene, tuple(p2fRectPoints[2]), tuple(p2fRectPoints[3]), (0, 255, 0), 3)
        cv2.line(imgOriginalScene, tuple(p2fRectPoints[3]), tuple(p2fRectPoints[0]), (0, 255, 0), 3)
    
    def clearAll(self):
        """Xóa tất cả"""
        self.imgOriginal = None
        self.imgPath = None
        self.licPlate = None
        
        self.originalImageLabel.config(image="", text="Chưa chọn ảnh")
        self.plateImageLabel.config(image="", text="Chưa phát hiện")
        self.threshImageLabel.config(image="", text="Chưa xử lý")
        self.resultLabel.config(text="---", fg="#2ecc71")
        
        self.statusVar.set("Đã xóa")


def main():
    root = tk.Tk()
    app = LicensePlateGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
