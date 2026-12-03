from tokenization.preprocess  import TextProcessor 

proc=TextProcessor(lang='eng',normalization=True,lower_case=True,
                   norm_ws=True,punc=False,remove_html=True,
                   remove_url=True)
urdu_proc=TextProcessor(lang='ur',normalization=True,lower_case=True,
                   norm_ws=True,punc=False,remove_html=True,
                   remove_url=True)
text="Hello How are You          Im acoeifi"

t=proc.validate_text(text)
print(t)
print("validated text\n")


html = "<p>Hello <b>world</b>! <a href='https://example.com'>Click here</a>.</p>"
rht=proc.remove_html_tags(html)
print(rht)
print("removed HTML tags\n")

text = "Check out https://example.com and http://test.org or www.site.net for more info."
print(proc.remove_urls(text))
print("removed url\n")

text="     Hello this \n\t NLP          we are building tranformer from scratch"
print(proc.white_space_norm(text))
print("Normalizer ehite spaces")

print("integration testing")
new_text=proc.process(text)
print(new_text)
print('passed integration tesing ')

tests="یار seriously آج کل کے weather</html> کا کوئی بھروسہ نہیں ہے، صبح sun تھا اور اب full بارش ho rahi hai! 🌧️😂 #LahoreWeather"
print(urdu_proc.process(tests))
