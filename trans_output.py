import os
import shutil


def organize_files():
    # 获取当前工作目录
    current_dir = os.getcwd()

    # 定义目标文件夹名称
    target_folder_name = "output"
    target_path = os.path.join(current_dir, target_folder_name)

    # 1. 检查并创建 output 文件夹
    if not os.path.exists(target_path):
        try:
            os.makedirs(target_path)
            print(f"已创建目标文件夹: {target_path}")
        except OSError as e:
            print(f"创建文件夹失败: {e}")
            return
    else:
        print(f"目标文件夹已存在: {target_path}")

    # 计数器
    moved_count = 0

    # 2. 遍历目录下的所有文件
    print("正在扫描文件...")
    for filename in os.listdir(current_dir):
        # 排除文件夹本身，只处理文件
        if os.path.isfile(os.path.join(current_dir, filename)):

            # 3. 判断条件：以 'output' 开头 且 以 '.txt' 结尾
            if filename.startswith("output") and filename.endswith(".txt"):

                source_file = os.path.join(current_dir, filename)
                destination_file = os.path.join(target_path, filename)

                try:
                    # 4. 移动文件
                    shutil.move(source_file, destination_file)
                    print(f"  [移动成功] {filename}")
                    moved_count += 1
                except Exception as e:
                    print(f"  [移动失败] {filename} -> {e}")

    # 总结
    print("-" * 30)
    if moved_count > 0:
        print(f"整理完成！共移动了 {moved_count} 个文件到 '{target_folder_name}/' 文件夹。")
    else:
        print("未找到符合条件的文件。")


if __name__ == "__main__":
    organize_files()