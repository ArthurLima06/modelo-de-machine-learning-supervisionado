from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Dados de exemplo (idade, renda)
X = [[25, 2000],
     [45, 5000],
     [35, 3000],
     [50, 7000]]

# Rótulos (0 = não compra, 1 = compra)
y = [0, 1, 0, 1]

# Separando treino e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25)

# Criando modelo supervisionado
modelo = DecisionTreeClassifier()
modelo.fit(X_train, y_train)

# Previsão
previsao = modelo.predict(X_test)

print("Acurácia:", accuracy_score(y_test, previsao))