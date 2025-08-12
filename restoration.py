import requests
from PIL import Image
from io import BytesIO
from config import HF_API_KEY

def gererate_inpainting_image(prompt,image_path,mask_path):
    API_URL="https://router.huggingface.co/hf-inference/models/stabilityai/stable-diffusion-3-medium-diffusers-inpainting"
    headers={
        "Authorization":f"Bearer {HF_API_KEY}"
        }
    with open(image_path,"rb") as img_file:
        image_data=img_file.read()
    with open(mask_path,"rb") as mask_file:
        mask_data=mask_file.read()
    payload={"inputs": prompt}
    files={
        "image": ("image.png",image_data,"image/png"),
        "mask":("mask.png",mask_data,"image/png")
    }

    response= requests.post(API_URL,headers=headers,data=payload,files=files)
    if response.status_code==200:
        inpainting_image=Image.opne(BytesIO(response.content))
        return inpainting_image
    else:
        raise Exception(f"Request failed with status code {response.status_code:}:{response.text}")

def main():
    print("welcome to the inpainting and restoration challenge!")
    print("provide a base image , a mask indicating the area to modify, amd text prompt describing the desire change, type exit to quit")
    while True:
        prompt=input("enter a description for the inpainting")

        if prompt.lower()=="exit":
            break
        image_path=input("enter the path to the base image for eg......, base_image.png")
        if image_path.lower()=="exit":
            break
        mask_path=input("enter the path to the mask image")
        if mask_path.lower()=="exit":
            break
        try:
            print("processing inpainting")
            result_image=gererate_inpainting_image(prompt,image_path,mask_path)

            save_option=input("do you want to save the inpainting image?")

            if save_option=="yes":
                file_name=input("enter the name of the file").strip()
                result_image.save(f"{file_name}")
                print("the image saved")
            print("-"*200)
        except Exception as e:
            print("An error occurred",e)

if __name__=="__main__":
    main()



