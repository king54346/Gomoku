# Dockerfile
FROM nginx:alpine

# 复制HTML、JS、CSS文件
COPY index.html /usr/share/nginx/html/

# 复制ONNX模型文件
COPY best_policy.onnx /usr/share/nginx/html/

# 复制nginx配置（可选）
COPY nginx.conf /etc/nginx/nginx.conf

# 暴露端口
EXPOSE 80

# 启动nginx
CMD ["nginx", "-g", "daemon off;"]
