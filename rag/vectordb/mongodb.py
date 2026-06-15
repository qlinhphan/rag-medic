import pymongo

def mongodb(address):
    myclient = pymongo.MongoClient(address)
    mydb = myclient["app"]
    mycol = mydb["rag"]
    return mycol