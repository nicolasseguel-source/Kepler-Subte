# Publicar KEPLER en la nube

La app ya corre en este computador. Para que Nicolas la abra desde cualquier PC sin instalar nada, lo más simple y gratis es Streamlit Community Cloud.

## Opción recomendada: Streamlit Community Cloud (queda publicada)

1. Abre https://share.streamlit.io
2. Pulsa **Continue to sign-in** y luego **Continue with GitHub**.
3. Entra con la cuenta de GitHub que es dueña de `nicolasseguel-source/Kepler-Subte`.
4. Si pide acceso a repositorios, pulsa **Authorize streamlit**.
5. Pulsa **Create app**.
6. Cuando pregunte si ya tienes una app, elige **Yup, I have an app**.
7. Completa:
   - Repository: `nicolasseguel-source/Kepler-Subte`
   - Branch: `master` (o esta rama de despliegue si aún no está fusionada)
   - Main file path: `ui/intro.py`
   - App URL: elige un nombre libre, por ejemplo `kepler-subte`
8. Pulsa **Deploy**.

Cuando termine, la dirección queda en `https://<nombre>.streamlit.app`. Esa sí permanece aunque se apague esta máquina.

## Otras opciones

- **Hugging Face Spaces**: Streamlit ahora va por Docker y en cuentas personales pide plan de pago. No es la mejor opción gratis.
- **Render / Railway**: también sirven, pero necesitan que Nicolas cree una cuenta y conecte el repo. En Render, el start command es:

```bash
streamlit run ui/intro.py --server.port=$PORT --server.address=0.0.0.0 --server.headless=true
```

## Mientras tanto

Mientras no se complete el paso de Streamlit Cloud, se puede abrir un túnel temporal desde esta máquina. Ese enlace se cae cuando se apaga el computador o el túnel.
